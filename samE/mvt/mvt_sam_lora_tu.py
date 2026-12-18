import torch
import torch.nn.functional as F

from torch import nn
from einops import rearrange, repeat
from samE.mvt.segment_anything import sam_model_registry
from samE.mvt.sam_lora_image_encoder import LoRA_Sam, LoRA_Sam_encoder


from samE.mvt.attn import (
    Conv2DBlock,
    Conv2DUpsampleBlock,
    PreNorm,
    Attention,
    cache_fn,
    DenseBlock,
    FeedForward,
    Fusion_up,
)


def get_model_para(model):
    param_size = 0
    trainable_param_size = 0
    param_num = 0
    trainable_para_num = 0
    for param in model.parameters():
        param_num += param.nelement()
        param_size += param.nelement() * param.element_size()
        trainable_para_num += param.nelement() if param.requires_grad else 0
        trainable_param_size += param.nelement() * param.element_size() if param.requires_grad else 0

    print(f"{model.__class__.__name__}'s parameter size: {param_size / 1024 / 1024}MB")
    print(
        f"{model.__class__.__name__}'s trainable parameter size: {trainable_param_size / 1024 / 1024}MB"
    )

    print(f"{model.__class__.__name__}'s parameter num: {param_num / 1000 / 1000}M")
    print(f"{model.__class__.__name__}'s trainable parameter num: {trainable_para_num / 1000 / 1000}M")


class MVTSAMlora(nn.Module):
    def __init__(
        self,
        depth,
        img_size,
        add_proprio,
        proprio_dim,
        add_lang,
        lang_dim,
        lang_len,
        img_feat_dim,
        feat_dim,
        im_channels,
        attn_dim,
        attn_heads,
        attn_dim_head,
        activation,
        weight_tie_layers,
        attn_dropout,
        decoder_dropout,
        img_patch_size,
        final_dim,
        self_cross_ver,
        add_corr,
        add_pixel_loc,
        add_depth,
        pe_fix,
        renderer_device="cuda:0",
        renderer=None,
        action_horizon=None,
        ifSAM=True,
        lora_finetune=True,
        ifsep=True,
        resize_rgb=False,
        task_now="",
        task_prompt=None,
        sam_checkpoint=None,
    ):
        """With language input, pe_fix applies positional embeddings to image tokens only."""

        super().__init__()
        self.depth = depth
        self.img_feat_dim = img_feat_dim
        self.img_size = img_size
        self.add_proprio = add_proprio
        self.proprio_dim = proprio_dim
        self.add_lang = add_lang
        self.lang_dim = lang_dim
        self.lang_len = lang_len
        self.im_channels = im_channels
        self.img_patch_size = img_patch_size
        self.final_dim = final_dim
        self.attn_dropout = attn_dropout
        self.decoder_dropout = decoder_dropout
        self.self_cross_ver = self_cross_ver
        self.add_corr = add_corr
        self.add_pixel_loc = add_pixel_loc
        self.add_depth = add_depth
        self.pe_fix = pe_fix
        self.act_horizon = action_horizon
        self.ifSAM = ifSAM
        self.lora_finetune = lora_finetune
        self.ifsep = ifsep
        self.resize_rgb = resize_rgb
        if self.ifSAM:
            self.feat_img_dim = 48
            self.sam_img_dim = 48
        else:
            self.feat_img_dim = 96
            self.sam_img_dim = 0

        if self.ifSAM:
            sam, _ = sam_model_registry["vit_b"](
                image_size=320 if self.resize_rgb else self.img_size,
                num_classes=1,
                checkpoint=sam_checkpoint,
            )
            if self.lora_finetune:
                lora_sam = LoRA_Sam(sam, 4)
                self.sam_image_encoder = lora_sam.sam.image_encoder
            else:
                for param in sam.image_encoder.parameters():
                    param.requires_grad = False
                self.sam_image_encoder = sam.image_encoder

        assert not renderer is None
        self.renderer = renderer
        self.num_img = self.renderer.num_img

        spatial_size = img_size // self.img_patch_size

        if self.add_proprio:
            self.input_dim_before_seq = self.im_channels * 2
        else:
            self.input_dim_before_seq = self.im_channels

        if add_lang:
            lang_emb_dim, lang_max_seq_len = lang_dim, lang_len
        else:
            lang_emb_dim, lang_max_seq_len = 0, 0
        self.lang_emb_dim = lang_emb_dim
        self.lang_max_seq_len = lang_max_seq_len

        if self.pe_fix:
            num_pe_token = spatial_size**2 * self.num_img
        else:
            num_pe_token = lang_max_seq_len + (spatial_size**2 * self.num_img)
        self.pos_encoding = nn.Parameter(
            torch.randn(
                1,
                num_pe_token,
                self.input_dim_before_seq,
            )
        )

        inp_img_feat_dim = self.img_feat_dim
        if self.add_corr:
            inp_img_feat_dim += 3
        if self.add_pixel_loc:
            inp_img_feat_dim += 3
            self.pixel_loc = torch.zeros((self.num_img, 3, self.img_size, self.img_size))
            self.pixel_loc[:, 0, :, :] = torch.linspace(-1, 1, self.num_img).unsqueeze(-1).unsqueeze(-1)
            self.pixel_loc[:, 1, :, :] = torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(-1)
            self.pixel_loc[:, 2, :, :] = torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(0)
        if self.add_depth:
            inp_img_feat_dim += 1

        if self.add_proprio:
            self.proprio_preprocess = DenseBlock(
                self.proprio_dim,
                32,
                norm="group",
                activation=activation,
            )

        self.patchify = Conv2DBlock(
            7 if self.ifsep else 10,
            self.feat_img_dim,
            kernel_sizes=self.img_patch_size,
            strides=self.img_patch_size,
            norm="group",
            activation=activation,
            padding=0,
        )

        if self.add_lang:
            self.lang_preprocess = DenseBlock(
                lang_emb_dim,
                self.im_channels * 2,
                norm="group",
                activation=activation,
            )

        if self.sam_img_dim != 0:
            self.fusion_up = Fusion_up(
                256,
                self.sam_img_dim,
                kernel_sizes=1,
                strides=1,
                norm=None,
                activation=activation,
            )

            self.fusion = Conv2DBlock(
                256,
                self.sam_img_dim,
                kernel_sizes=1,
                strides=1,
                norm=None,
                activation=activation,
            )

        self.fc_bef_attn = DenseBlock(
            self.input_dim_before_seq,
            attn_dim,
            norm=None,
            activation=None,
        )
        self.fc_aft_attn = DenseBlock(
            attn_dim,
            self.input_dim_before_seq,
            norm=None,
            activation=None,
        )

        get_attn_attn = lambda: PreNorm(
            attn_dim,
            Attention(
                attn_dim,
                heads=attn_heads,
                dim_head=attn_dim_head,
                dropout=attn_dropout,
            ),
        )
        get_attn_ff = lambda: PreNorm(attn_dim, FeedForward(attn_dim))
        get_attn_attn, get_attn_ff = map(cache_fn, (get_attn_attn, get_attn_ff))
        self.layers = nn.ModuleList([])
        cache_args = {"_cache": weight_tie_layers}
        attn_depth = depth

        for _ in range(attn_depth):
            self.layers.append(nn.ModuleList([get_attn_attn(**cache_args), get_attn_ff(**cache_args)]))

        self.up0 = Conv2DUpsampleBlock(
            self.input_dim_before_seq,
            self.im_channels,
            kernel_sizes=self.img_patch_size - 1 - self.img_patch_size % 2,
            strides=self.img_patch_size,
            norm=None,
            activation=activation,
        )

        final_inp_dim = self.im_channels + 10

        self.final = Conv2DBlock(
            final_inp_dim,
            self.act_horizon * self.im_channels,
            kernel_sizes=3,
            strides=1,
            norm=None,
            activation=activation,
        )

        self.trans_decoder = Conv2DBlock(
            self.final_dim,
            1,
            kernel_sizes=3,
            strides=1,
            norm=None,
            activation=None,
        )

        feat_out_size = feat_dim
        feat_fc_dim = 0
        feat_fc_dim += self.input_dim_before_seq
        feat_fc_dim += self.final_dim

        self.feat_fc = nn.Sequential(
            nn.Linear(self.num_img * feat_fc_dim, feat_fc_dim),
            nn.ReLU(),
            nn.Linear(feat_fc_dim, feat_fc_dim // 2),
            nn.ReLU(),
            nn.Linear(feat_fc_dim // 2, feat_out_size),
        )

        self.num_prompt = 5
        self.mutimodel_prompt = torch.nn.Parameter(torch.empty(self.num_prompt, attn_dim))
        torch.nn.init.kaiming_normal_(self.mutimodel_prompt, nonlinearity="relu")
        self.task_prompt = {} if task_prompt is None else task_prompt
        self.task_now = task_now

    def get_pt_loc_on_img(self, pt, dyn_cam_info):
        """Project local 3D points into image coordinates of shape (batch, points, views, 2)."""
        pt_img = self.renderer.get_pt_loc_on_img(pt, fix_cam=True, dyn_cam_info=dyn_cam_info)
        return pt_img

    def forward(
        self,
        img,
        proprio=None,
        lang_emb=None,
        route_joint_tokens=None,
        **kwargs,
    ):
        """Encode a batch of rendered views shaped (batch, views, channels, height, width)."""
        bs, num_img, img_feat_dim, h, w = img.shape

        num_pat_img = h // self.img_patch_size
        assert num_img == self.num_img
        assert h == w == self.img_size

        img = img.view(bs * num_img, img_feat_dim, h, w)
        d0 = img

        if self.ifSAM:
            rgb_img = img[:, 3:6]  # Channels 3:6 contain RGB for the SAM encoder.

            if self.resize_rgb:
                rgb_img = F.interpolate(rgb_img, size=(320, 320), mode="bilinear", align_corners=True)
            sam_out = self.sam_image_encoder(rgb_img)
            if num_pat_img == sam_out.shape[-1]:
                rgb_img = self.fusion(sam_out)
            else:
                rgb_img = self.fusion_up(sam_out)
            rgb_img = (
                rgb_img.view(
                    bs,
                    num_img,
                    self.sam_img_dim,
                    num_pat_img,
                    num_pat_img,
                )
                .transpose(1, 2)
                .clone()
            )

        if self.ifsep:
            indices = [0, 1, 2, 6, 7, 8, 9]
            feat_img = img[:, indices]
        else:
            feat_img = img

        feat_img = self.patchify(feat_img)
        feat_img = (
            feat_img.view(
                bs,
                num_img,
                self.feat_img_dim,
                num_pat_img,
                num_pat_img,
            )
            .transpose(1, 2)
            .clone()
        )
        _, _, _d, _h, _w = feat_img.shape
        if self.add_proprio:
            p = self.proprio_preprocess(proprio)
            p = p.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).repeat(1, 1, _d, _h, _w)

            ins = (
                torch.cat([rgb_img, feat_img, p], dim=1)
                if self.ifSAM
                else torch.cat([feat_img, p], dim=1)
            )

        ins = rearrange(ins, "b d ... -> b ... d")

        ins_orig_shape = ins.shape

        ins = rearrange(ins, "b ... d -> b (...) d")
        if self.pe_fix:
            ins += self.pos_encoding

        num_lang_tok = 0
        if self.add_lang:
            l = self.lang_preprocess(lang_emb.view(bs * self.lang_max_seq_len, self.lang_emb_dim))
            l = l.view(bs, self.lang_max_seq_len, -1)
            num_lang_tok = l.shape[1]
            ins = torch.cat((l, ins), dim=1)
        if not self.pe_fix:
            ins = ins + self.pos_encoding

        x = self.fc_bef_attn(ins)
        if self.self_cross_ver not in (0, 1):
            raise ValueError(f"Unknown attention layout: {self.self_cross_ver}")
        split = len(self.layers) // 2 if self.self_cross_ver == 1 else 0
        if split:
            language, views = x[:, :num_lang_tok], x[:, num_lang_tok:]
            views = views.reshape(bs * num_img, num_pat_img * num_pat_img, -1)
            for self_attn, self_ff in self.layers[:split]:
                views = self_attn(views) + views
                views = self_ff(views) + views
            x = torch.cat((language, views.reshape(bs, -1, views.shape[-1])), dim=1)

        # Joint attention receives [P, T, O] (Eq. 2).
        prompts = self.mutimodel_prompt.unsqueeze(0).expand(bs, -1, -1)
        x = torch.cat((prompts, x), dim=1)
        if route_joint_tokens is not None:
            x = route_joint_tokens(x)
        for self_attn, self_ff in self.layers[split:]:
            x = self_attn(x) + x
            x = self_ff(x) + x

        projected = x[:, :self.num_prompt].mean(dim=1, keepdim=True)
        x = x[:, self.num_prompt + num_lang_tok:] + projected
        task_prompt = self.task_prompt
        task_prompt[self.task_now] = projected.detach().mean(dim=0).squeeze(0)

        x = self.fc_aft_attn(x)

        x = x.view(bs, *ins_orig_shape[1:-1], x.shape[-1])
        x = rearrange(x, "b ... d -> b d ...")

        feat = []
        _feat = torch.max(torch.max(x, dim=-1)[0], dim=-1)[0]

        _feat = rearrange(_feat, "b c n -> b (c n)")
        feat.append(repeat(_feat, f"b d -> b {self.act_horizon} d"))

        x = (
            x.transpose(1, 2)
            .clone()
            .view(bs * self.num_img, self.input_dim_before_seq, num_pat_img, num_pat_img)
        )
        u0 = self.up0(x)
        u0 = torch.cat([u0, d0], dim=1)
        u = self.final(u0)

        u = u.view(bs * num_img, self.act_horizon, -1, h, w)
        u = rearrange(u, "bn ah c h w -> (bn ah) c h w")

        trans = self.trans_decoder(u).view(bs, num_img, self.act_horizon, h, w)

        hm = F.softmax(trans.detach().view(bs, num_img, self.act_horizon, h * w), -1).view(
            bs * num_img * self.act_horizon, 1, h * w
        )  # Detaching the heatmap isolates the translation decoder from the feature loss.
        hm = hm.view(bs * num_img * self.act_horizon, 1, h, w)

        _feat = torch.sum(hm * u, dim=[2, 3])
        _feat = _feat.view(bs, num_img, self.act_horizon, -1)
        _feat = rearrange(_feat, "b n ah c -> b ah (n c)")

        feat.append(_feat)
        feat = torch.cat(feat, dim=-1)

        feat = self.feat_fc(feat)

        out = {
            "trans": trans,
            "feat": feat,
        }  # Shapes: (batch, views, horizon, height, width) and (batch, horizon, features).

        return out, task_prompt

    def get_wpt(self, q_trans, dyn_cam_info, y_q=None):
        """Decode a 3D waypoint from per-view translation logits."""
        nc = self.num_img
        h = w = self.img_size
        bs = q_trans.shape[0]

        q_trans = q_trans.transpose(1, 2)
        hm = torch.nn.functional.softmax(q_trans, 2)
        hm = hm.view(bs, nc, h, w)

        if dyn_cam_info is None:
            dyn_cam_info_itr = (None,) * bs
        else:
            dyn_cam_info_itr = dyn_cam_info

        pred_wpt = [
            self.renderer.get_max_3d_frm_hm_cube(
                hm[i : i + 1],
                fix_cam=True,
                dyn_cam_info=dyn_cam_info_itr[i : i + 1] if not (dyn_cam_info_itr[i] is None) else None,
            )
            for i in range(bs)
        ]
        pred_wpt = torch.cat(pred_wpt, 0)

        assert y_q is None

        return pred_wpt

    def free_mem(self):

        self.renderer.free_mem()

    def switch_encoder_trainable(self, trainable=True):
        for param in self.sam_image_encoder.parameters():
            param.requires_grad = trainable

    def switch_whole_trainable(self, trainable=True):
        for param in self.parameters():
            param.requires_grad = trainable

    def add_lora2encoder(self):
        lora_sam_encoder = LoRA_Sam_encoder(self.sam_image_encoder, 4)
        self.sam_image_encoder = lora_sam_encoder.sam_encoder
