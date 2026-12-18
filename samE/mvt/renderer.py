from typing import Optional, Tuple

import torch

from torch import nn
from pytorch3d.structures import Pointclouds
from pytorch3d.renderer import (
    look_at_view_transform,
    FoVOrthographicCameras,
    PointsRasterizationSettings,
    PointsRasterizer,
    AlphaCompositor,
    NormWeightedCompositor,
)


# source: https://discuss.pytorch.org/t/batched-index-select/9115/6
def batched_index_select(inp, dim, index):
    """
    input: B x * x ... x *
    dim: 0 < scalar
    index: B x M
    """
    views = [inp.shape[0]] + [1 if i != dim else -1 for i in range(1, len(inp.shape))]
    expanse = list(inp.shape)
    expanse[0] = -1
    expanse[dim] = -1
    index = index.view(views).expand(expanse)
    return torch.gather(inp, dim, index)


def get_cube_R_T(
    with_scale=False,
):
    """Return camera rotations and translations for the selected cube views."""
    elev_azim = {
        "top": (0, 0),
        "front": (90, 0),
        "back": (270, 0),
        "left": (0, 90),
        "right": (0, 270),
    }

    elev = torch.tensor([elev for _, (elev, azim) in elev_azim.items()])
    azim = torch.tensor([azim for _, (elev, azim) in elev_azim.items()])

    up = []
    dist = []
    scale = []
    for view in elev_azim:
        if view in ["left", "right"]:
            up.append((0, 0, 1))
        else:
            up.append((0, 1, 0))

        dist.append(1)
        scale.append((1, 1, 1))

    R, T = look_at_view_transform(dist=dist, elev=elev, azim=azim, up=up)
    out = [R, T]
    if with_scale:
        out.append(scale)
    return out


def select_feat_from_hm(
    pt_cam: torch.Tensor, hm: torch.Tensor, pt_cam_wei: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor]:
    """Interpolate heatmap features from the four neighbors of each projected point.

    pt_cam has shape (views, points, 2). pt_cam_wei supplies optional per-point weights. Return features of shape (views, points, channels) and the indices and weights for reuse.
    """
    nc, nw, h, w = hm.shape
    npt = pt_cam.shape[1]
    if pt_cam_wei is None:
        pt_cam_wei = torch.ones((nc, npt), device=hm.device)
    else:
        pt_cam_wei = pt_cam_wei.clone()

    pt_cam_wei[pt_cam[:, :, 0] < 0] = 0
    pt_cam_wei[pt_cam[:, :, 1] < 0] = 0
    pt_cam_wei[pt_cam[:, :, 0] > (w - 1)] = 0
    pt_cam_wei[pt_cam[:, :, 1] > (h - 1)] = 0

    pt_cam = pt_cam.unsqueeze(2).repeat([1, 1, 4, 1])
    pt_cam_con = pt_cam.detach().clone()

    pt_cam[:, :, 0, 0] = torch.floor(pt_cam[:, :, 0, 0])
    pt_cam[:, :, 0, 1] = torch.floor(pt_cam[:, :, 0, 1])
    pt_cam[:, :, 1, 0] = torch.floor(pt_cam[:, :, 1, 0])
    pt_cam[:, :, 1, 1] = torch.ceil(pt_cam[:, :, 1, 1])
    pt_cam[:, :, 2, 0] = torch.ceil(pt_cam[:, :, 2, 0])
    pt_cam[:, :, 2, 1] = torch.floor(pt_cam[:, :, 2, 1])
    pt_cam[:, :, 3, 0] = torch.ceil(pt_cam[:, :, 3, 0])
    pt_cam[:, :, 3, 1] = torch.ceil(pt_cam[:, :, 3, 1])
    pt_cam = pt_cam.long()
    # Wrap neighbor indices at the boundary before gathering from the heatmap.
    pt_cam[:, :, :, 0] = torch.fmod(pt_cam[:, :, :, 0], int(w))
    pt_cam[:, :, :, 1] = torch.fmod(pt_cam[:, :, :, 1], int(h))
    pt_cam[pt_cam < 0] = 0

    pt_cam_dis = 1 / (torch.sqrt(torch.sum((pt_cam_con - pt_cam) ** 2, dim=-1)) + 1e-10)
    pt_cam_wei = pt_cam_wei.unsqueeze(-1) * pt_cam_dis
    _pt_cam_wei = torch.sum(pt_cam_wei, dim=-1, keepdim=True)
    _pt_cam_wei[_pt_cam_wei == 0.0] = 1
    pt_cam_wei = pt_cam_wei / _pt_cam_wei

    hm = hm.permute(0, 2, 3, 1).view(nc, h * w, nw)
    pt_cam = pt_cam.view(nc, 4 * npt, 2)
    pt_cam = (pt_cam[:, :, 1] * w) + pt_cam[:, :, 0]
    pt_cam_val = batched_index_select(hm, dim=1, index=pt_cam)
    pt_cam_val = pt_cam_val.view(nc, npt, 4, nw)
    pt_cam_val = torch.sum(pt_cam_val * pt_cam_wei.unsqueeze(-1), dim=2)
    return pt_cam_val, pt_cam, pt_cam_wei


def select_feat_from_hm_cache(
    pt_cam: torch.Tensor,
    hm: torch.Tensor,
    pt_cam_wei: torch.Tensor,
) -> torch.Tensor:
    """Reuse the neighbor indices and interpolation weights from select_feat_from_hm."""

    nc, nw, h, w = hm.shape
    hm = hm.permute(0, 2, 3, 1).view(nc, h * w, nw)
    pt_cam_val = batched_index_select(hm, dim=1, index=pt_cam)
    pt_cam_val = pt_cam_val.view(nc, -1, 4, nw)
    pt_cam_val = torch.sum(pt_cam_val * pt_cam_wei.unsqueeze(-1), dim=2)
    return pt_cam_val


class PointsRendererWithDepth(nn.Module):
    """Render point features with an optional depth channel."""

    def __init__(self, rasterizer, compositor) -> None:
        super().__init__()
        self.rasterizer = rasterizer
        self.compositor = compositor

    def to(self, device):
        # PyTorch3D cameras require an explicit device transfer.
        self.rasterizer = self.rasterizer.to(device)
        self.compositor = self.compositor.to(device)
        return self

    def forward(self, point_clouds, with_depth=False, **kwargs) -> torch.Tensor:

        fragments = self.rasterizer(point_clouds, **kwargs)
        # PyTorch3D z-buffer conventions: https://github.com/facebookresearch/pytorch3d/issues/1147
        if with_depth:
            depth = fragments.zbuf[..., 0]
            _, h, w = depth.shape
            depth_0 = depth == -1
            depth_sum = torch.sum(depth, (1, 2)) + torch.sum(depth_0, (1, 2))
            depth_mean = depth_sum / ((h * w) - torch.sum(depth_0, (1, 2)))
            depth -= depth_mean.unsqueeze(-1).unsqueeze(-1)
            depth[depth_0] = -1

        r = self.rasterizer.raster_settings.radius

        dists2 = fragments.dists.permute(0, 3, 1, 2)
        weights = 1 - dists2 / (r * r)
        images = self.compositor(
            fragments.idx.long().permute(0, 3, 1, 2),
            weights,
            point_clouds.features_packed().permute(1, 0),
            **kwargs,
        )
        images = images.permute(0, 2, 3, 1)

        if with_depth:
            images = torch.cat((images, depth.unsqueeze(-1)), dim=-1)

        return images


class BoxRenderer:
    """Render point clouds with fixed or dynamic cameras and project waypoints between views and the scene."""

    def __init__(
        self,
        device,
        img_size,
        radius=0.012,
        points_per_pixel=5,
        compositor="norm",
        with_depth=False,
    ):
        self.device = device
        self.img_size = img_size
        self.radius = radius
        self.points_per_pixel = points_per_pixel
        self.compositor = compositor
        self.with_depth = with_depth

        self.init()

    def init(self):
        h, w = self.img_size
        assert h == w

        self._raster_settings = PointsRasterizationSettings(
            image_size=self.img_size,
            radius=self.radius,
            points_per_pixel=self.points_per_pixel,
            bin_size=0,
        )

        if self.compositor == "alpha":
            self._compositor = AlphaCompositor()
        elif self.compositor == "norm":
            self._compositor = NormWeightedCompositor()
        else:
            assert False, f"{self.compositor} is not valid"

        self._fix_cam = None
        self._fix_ren = None

        self._get_fix_cam()
        self._get_fix_ren()

        self.num_img = self.num_fix_cam

        self._pts = None
        self._fix_pts_cam = None
        self._fix_pts_cam_wei = None

    def _get_fix_cam(self):
        if self._fix_cam is None:
            R, T, scale = get_cube_R_T(
                with_scale=True,
            )
            assert len(R.shape) == len(T.shape) + 1 == 3

            self._fix_cam = FoVOrthographicCameras(
                device=self.device,
                R=R,
                T=T,
                znear=0.01,
                scale_xyz=scale,
            )
            self.num_fix_cam = len(R)

        return self._fix_cam

    def _get_fix_ren(self):

        if self._fix_ren is None:
            rasterizer = PointsRasterizer(
                cameras=self._get_fix_cam(), raster_settings=self._raster_settings
            )
            self._fix_ren = PointsRendererWithDepth(rasterizer=rasterizer, compositor=self._compositor)

        return self._fix_ren

    def _get_dyn_cam(self, _dyn_cam_info):
        """Dynamic cameras use a rotation, translation, scale and optional intrinsic matrix."""
        R, T, scale, K = _dyn_cam_info

        assert len(scale.shape) == 2
        assert len(R.shape) == len(T.shape) + 1 == 3
        assert T.shape[0] == R.shape[0] == scale.shape[0]
        assert R.shape[1] == R.shape[2] == T.shape[1] == 3
        assert (K is None) or ((len(K.shape) == 3) and (K.shape == (R.shape[0], 4, 4)))

        dyn_cam = FoVOrthographicCameras(device=self.device, R=R, T=T, znear=0.01, scale_xyz=scale, K=K)

        return dyn_cam

    def _get_dyn_ren(self, _dyn_cam_info):
        """Dynamic cameras use a rotation, translation, scale and optional intrinsic matrix."""
        rasterizer = PointsRasterizer(
            cameras=self._get_dyn_cam(_dyn_cam_info),
            raster_settings=self._raster_settings,
        )
        dyn_ren = PointsRendererWithDepth(rasterizer=rasterizer, compositor=self._compositor)
        return dyn_ren

    def img_norm(self, img):
        """Rescale features when the normalized compositor's maximum slightly exceeds one."""
        if self.compositor == "norm":
            if self.with_depth:
                if img[..., :-1].max() > 1:
                    assert img[..., :-1].max() < 1.001, img[..., :-1].max()
                    img[..., :-1] /= img[..., :-1].max()
            else:
                if img.max() > 1:
                    assert img.max() < 1.001
                    img /= img.max()
        return img

    @torch.no_grad()
    def __call__(self, pc, feat, fix_cam=True, dyn_cam_info=None):
        """Render XYZ points and their features into one feature image per view, with optional depth."""
        assert pc.shape[-1] == 3
        assert len(pc.shape) == 2
        assert len(feat.shape) == 2
        assert isinstance(pc, torch.Tensor)
        assert (dyn_cam_info is None) or (
            isinstance(dyn_cam_info, (list, tuple)) and isinstance(dyn_cam_info[0], tuple)
        ), dyn_cam_info

        pc = [pc]
        feat = [feat]
        img = []

        if fix_cam:
            p3d_pc = Pointclouds(points=pc, features=feat)
            p3d_pc = p3d_pc.extend(self.num_fix_cam)
            renderer = self._get_fix_ren()
            fix_img = renderer(p3d_pc, with_depth=self.with_depth)
            fix_img = self.img_norm(fix_img)
            img.append(fix_img)

        if not dyn_cam_info is None:
            assert len(dyn_cam_info) == 1
            dyn_cam_info = dyn_cam_info[0]
            num_dyn_img = dyn_cam_info[0].shape[0]
            p3d_pc = Pointclouds(points=pc, features=feat)
            p3d_pc = p3d_pc.extend(num_dyn_img)
            renderer = self._get_dyn_ren(_dyn_cam_info=dyn_cam_info)
            dyn_img = renderer(p3d_pc, with_depth=self.with_depth)
            dyn_img = self.img_norm(dyn_img)
            img.append(dyn_img)

        img = torch.cat(img, 0)
        return img

    @torch.no_grad()
    def get_pt_loc_on_img(self, pt, fix_cam=True, dyn_cam_info=None):
        """Project 3D points to image-index coordinates in (batch, points, views, xy) order."""
        assert len(pt.shape) == 3
        assert pt.shape[-1] == 3
        bs, np = pt.shape[0:2]
        assert (dyn_cam_info is None) or (
            isinstance(dyn_cam_info, (list, tuple)) and isinstance(dyn_cam_info[0], tuple)
        ), dyn_cam_info

        pt_img = []
        if fix_cam:
            fix_cam = self._get_fix_cam()
            pt_scr = fix_cam.transform_points_screen(pt.view(-1, 3), image_size=self.img_size)[..., 0:2]
            if len(fix_cam) == 1:
                pt_scr = pt_scr.unsqueeze(0)

            pt_scr = torch.transpose(pt_scr, 0, 1)
            h, w = self.img_size
            fix_pt_img = pt_scr - torch.tensor((1 / w, 1 / h)).to(pt_scr.device)
            fix_pt_img = fix_pt_img.view(bs, np, len(fix_cam), 2)
            pt_img.append(fix_pt_img)

        if not dyn_cam_info is None:
            assert pt.shape[0] == len(dyn_cam_info)
            dyn_pt_img = []
            for _pt, _dyn_cam_info in zip(pt, dyn_cam_info):
                dyn_cam = self._get_dyn_cam(_dyn_cam_info)
                _pt_scr = dyn_cam.transform_points_screen(_pt, image_size=self.img_size)[..., 0:2]
                if len(dyn_cam) == 1:
                    _pt_scr = _pt_scr.unsqueeze(0)

                _pt_scr = torch.transpose(_pt_scr, 0, 1)
                h, w = self.img_size
                _dyn_pt_img = _pt_scr - torch.tensor((1 / w, 1 / h)).to(_pt_scr.device)
                dyn_pt_img.append(_dyn_pt_img.unsqueeze(0))

            dyn_pt_img = torch.cat(dyn_pt_img, 0)
            pt_img.append(dyn_pt_img)

        pt_img = torch.cat(pt_img, 2)

        return pt_img

    @torch.no_grad()
    def get_feat_frm_hm_cube(self, hm, fix_cam=True, dyn_cam_info=None):
        """Sample each view's heatmap at the projected 3D grid points. Return the view features and grid coordinates."""
        x, nc, h, w = hm.shape
        assert x == 1
        assert (dyn_cam_info is None) or (
            isinstance(dyn_cam_info, (list, tuple)) and isinstance(dyn_cam_info[0], tuple)
        ), dyn_cam_info
        num_dyn_img = 0
        if not dyn_cam_info is None:
            num_dyn_img = dyn_cam_info[0][0].shape[0]
        expected_views = (self.num_fix_cam if fix_cam else 0) + num_dyn_img
        if nc != expected_views or not expected_views:
            raise ValueError(f"Expected {expected_views} camera heatmaps, got {nc}")
        assert self.img_size == (h, w)

        if self._pts is None:
            res = self.img_size[0]
            pts = torch.linspace(-1 + (1 / res), 1 - (1 / res), res).to(hm.device)
            pts = torch.cartesian_prod(pts, pts, pts)
            self._pts = pts

        pts_hm = []
        if fix_cam:
            if self._fix_pts_cam is None:
                pts_img = self.get_pt_loc_on_img(self._pts.unsqueeze(0)).squeeze(0)
                fix_pts_hm, pts_cam, pts_cam_wei = select_feat_from_hm(
                    pts_img.transpose(0, 1), hm.transpose(0, 1)[0 : self.num_fix_cam]
                )
                self._fix_pts_cam = pts_cam
                self._fix_pts_cam_wei = pts_cam_wei
            else:
                pts_cam = self._fix_pts_cam
                pts_cam_wei = self._fix_pts_cam_wei
                fix_pts_hm = select_feat_from_hm_cache(
                    pts_cam, hm.transpose(0, 1)[0 : self.num_fix_cam], pts_cam_wei
                )
            pts_hm.append(fix_pts_hm)

        if not dyn_cam_info is None:
            pts_img = self.get_pt_loc_on_img(
                self._pts.unsqueeze(0),
                fix_cam=False,
                dyn_cam_info=dyn_cam_info,
            ).squeeze(0)
            dyn_pts_hm, _, _ = select_feat_from_hm(
                pts_img.transpose(0, 1), hm.transpose(0, 1)[-num_dyn_img:]
            )
            pts_hm.append(dyn_pts_hm)

        pts_hm = torch.cat(pts_hm, 0)
        return pts_hm, self._pts

    @torch.no_grad()
    def get_max_3d_frm_hm_cube(self, hm, fix_cam=True, dyn_cam_info=None):
        """Return the 3D grid point with the largest combined heatmap score across views."""
        x, nc, h, w = hm.shape
        assert x == 1
        assert (dyn_cam_info is None) or (
            isinstance(dyn_cam_info, (list, tuple)) and isinstance(dyn_cam_info[0], tuple)
        ), dyn_cam_info
        num_dyn_img = 0
        if not dyn_cam_info is None:
            num_dyn_img = dyn_cam_info[0][0].shape[0]
            assert len(dyn_cam_info) == 1
        expected_views = (self.num_fix_cam if fix_cam else 0) + num_dyn_img
        if nc != expected_views or not expected_views:
            raise ValueError(f"Expected {expected_views} camera heatmaps, got {nc}")
        assert self.img_size == (h, w)

        pts_hm, pts = self.get_feat_frm_hm_cube(hm, fix_cam, dyn_cam_info)
        pts_hm = pts_hm.permute(2, 1, 0)
        pts_hm = torch.mean(pts_hm, -1)
        ind_max_pts = torch.argmax(pts_hm, -1)
        return pts[ind_max_pts]

    def free_mem(self):
        del self._pts
        del self._fix_pts_cam
        del self._fix_pts_cam_wei
        self._pts = None
        self._fix_pts_cam = None
        self._fix_pts_cam_wei = None
        if torch.device(self.device).type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
