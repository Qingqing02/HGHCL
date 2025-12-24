import torch
from torch import nn
import torch.nn.functional as F
from Params import args
import numpy as np
import random
import math
from Utils.Utils import *


init = nn.init.xavier_uniform_
uniformInit = nn.init.uniform


class Model(nn.Module):
    def __init__(self, image_embedding, text_embedding, audio_embedding=None):
        super(Model, self).__init__()
        self.uEmbeds = nn.Parameter(init(torch.empty(args.user, args.latdim)))
        self.iEmbeds = nn.Parameter(init(torch.empty(args.item, args.latdim)))
        self.gcnLayers = nn.Sequential(*[GCNLayer() for i in range(args.gnn_layer)])
        self.struct_gcn_layers = nn.Sequential(*[GCNLayer() for i in range(args.gnn_layer)])
        self.edgeDropper = SpAdjDropEdge(args.keepRate)
        self.user_item_csr = None

        if args.trans == 1:
            self.image_trans = nn.Linear(args.image_feat_dim, args.latdim)
            self.text_trans = nn.Linear(args.text_feat_dim, args.latdim)
        elif args.trans == 0:
            self.image_trans = nn.Parameter(init(torch.empty(size=(args.image_feat_dim, args.latdim))))
            self.text_trans = nn.Parameter(init(torch.empty(size=(args.text_feat_dim, args.latdim))))
        else:
            self.image_trans = nn.Parameter(init(torch.empty(size=(args.image_feat_dim, args.latdim))))
            self.text_trans = nn.Linear(args.text_feat_dim, args.latdim)

        if audio_embedding != None:
            if args.trans == 1:
                self.audio_trans = nn.Linear(args.audio_feat_dim, args.latdim)
            else:
                self.audio_trans = nn.Parameter(init(torch.empty(size=(args.audio_feat_dim, args.latdim))))

        self.image_embedding = image_embedding
        self.text_embedding = text_embedding
        if audio_embedding != None:
            self.audio_embedding = audio_embedding
        else:
            self.audio_embedding = None
        self.user_fusion_layer = nn.Linear(args.latdim * 2, args.latdim)
        self.item_fusion_layer = nn.Linear(args.latdim * 2, args.latdim)

        self.diffusion = GaussianDiffusion(args.noise_scale, args.noise_min, args.noise_max, args.steps)

        out_dims = eval(args.dims) + [args.latdim]
        in_dims = out_dims[::-1]
        self.denoise_net = Denoise(in_dims, out_dims, args.d_emb_size, args.latdim, norm=args.norm)

        if audio_embedding != None:
            self.modal_weight = nn.Parameter(torch.Tensor([0.3333, 0.3333, 0.3333]))
        else:
            self.modal_weight = nn.Parameter(torch.Tensor([0.5, 0.5]))

        self.softmax = nn.Softmax(dim=0)
        self.dropout = nn.Dropout(p=0.1)
        self.leakyrelu = nn.LeakyReLU(0.2)
        self.user_item_adj = None

    def set_user_item_adj(self, adj):
        self.user_item_adj = adj
        self.user_item_csr = None

    def getItemEmbeds(self):
        return self.iEmbeds

    def getUserEmbeds(self):
        return self.uEmbeds

    def getImageFeats(self):
        if args.trans == 0 or args.trans == 2:
            image_feats = self.leakyrelu(torch.mm(self.image_embedding, self.image_trans))
            return image_feats
        else:
            return self.image_trans(self.image_embedding)

    def getTextFeats(self):
        if args.trans == 0:
            text_feats = self.leakyrelu(torch.mm(self.text_embedding, self.text_trans))
            return text_feats
        else:
            return self.text_trans(self.text_embedding)

    def getAudioFeats(self):
        if self.audio_embedding == None:
            return None
        else:
            if args.trans == 0:
                audio_feats = self.leakyrelu(torch.mm(self.audio_embedding, self.audio_trans))
            else:
                audio_feats = self.audio_trans(self.audio_embedding)
        return audio_feats

    def generate_struct_view(self, adj):
        embeds = torch.cat([self.uEmbeds, self.iEmbeds], dim=0)
        embeds_lst = [embeds]
        for gcn in self.struct_gcn_layers:
            embeds = gcn(adj, embeds_lst[-1])
            embeds_lst.append(embeds)
        struct_embeds = sum(embeds_lst)
        return struct_embeds[:args.user], struct_embeds[args.user:]

    def fuse_views(self, struct_embeds, modal_embeds, is_user=True):

        if modal_embeds.dim() == 3:
            modal_embeds = modal_embeds.squeeze(0)

        if is_user:
            modal_reduced = modal_embeds.mean(dim=0, keepdim=True)
            modal_reduced = modal_reduced.expand(struct_embeds.size(0), -1)
            fused = torch.cat([struct_embeds, modal_reduced], dim=-1)
            fused = self.user_fusion_layer(fused)
        else:
            modal_reduced = modal_embeds.mean(dim=0, keepdim=True)
            modal_reduced = modal_reduced.expand(struct_embeds.size(0), -1)
            fused = torch.cat([struct_embeds, modal_reduced], dim=-1)
            fused = self.item_fusion_layer(fused)
        return self.leakyrelu(fused)

    def get_user_neighbors(self, user_idx, item_embeds):
        user_embeds = self.uEmbeds[user_idx]
        sim_scores = torch.matmul(user_embeds, item_embeds.t())
        _, topk_indices = torch.topk(sim_scores, k=min(args.neighbors, args.item))
        return topk_indices


    def diffuse_view(self, fused_user_view, fused_item_view, user_idx, struct_user, steps=args.steps):
        batch_size = user_idx.size(0)
        user_neighbors = self.get_user_neighbors(user_idx, fused_item_view)
        neighbor_mask = (user_neighbors >= 0)
        neighbor_embeds_all = fused_item_view[user_neighbors]
        neighbor_embeds = torch.zeros(batch_size, fused_item_view.size(1), device=fused_item_view.device)
        valid_counts = neighbor_mask.sum(dim=1, keepdim=True)  # [batch_size, 1]
        valid_counts = torch.where(valid_counts > 0, valid_counts, torch.ones_like(valid_counts))  # 避免除0
        neighbor_embeds = (neighbor_embeds_all * neighbor_mask.unsqueeze(-1)).sum(dim=1) / valid_counts
        no_neighbor_mask = (valid_counts.squeeze() == 0)
        if no_neighbor_mask.any():
            global_mean = fused_item_view.mean(dim=0)
            neighbor_embeds[no_neighbor_mask] = global_mean
        condition = fused_user_view[user_idx]
        x_t = neighbor_embeds
        negative_samples = []
        step_interval = max(1, steps // args.neg_sample_num)
        for t in range(steps - 1, -1, -1):
            if t > 0:
                noise = torch.randn_like(x_t)
                x_t = self.diffusion.q_sample(x_t, t, noise)
            x_t = self.diffusion.p_sample_conditioned(self.denoise_net, x_t, t, condition)
            if t % step_interval == 0 and len(negative_samples) < args.neg_sample_num:
                t_tensor = torch.tensor([t] * x_t.shape[0]).cuda()
                model_mean, model_log_variance = self.diffusion.p_mean_variance(self.denoise_net, x_t, t_tensor,
                                                                                condition)
                perturbed = model_mean + torch.exp(0.5 * model_log_variance) * torch.randn_like(x_t)
                negative_samples.append(perturbed.detach().clone())
        contrastive_view = fused_item_view.clone()
        neighbor_indices = user_neighbors.flatten()
        expanded_x_t = x_t.repeat_interleave(user_neighbors.size(1), dim=0)
        valid_mask = neighbor_indices >= 0
        if valid_mask.any():
            valid_indices = neighbor_indices[valid_mask]
            valid_x_t = expanded_x_t[valid_mask]
            contrastive_view[valid_indices] = valid_x_t
        return contrastive_view.detach(),  negative_samples


    def forward_MM(self, adj, image_adj, text_adj, audio_adj=None, user_idx=None):
        struct_user, struct_item = self.generate_struct_view(adj)
        if audio_adj is not None:
            image_user_cl, image_item_cl, text_user_cl, text_item_cl, audio_user_cl, audio_item_cl = self.forward_cl_MM(
                adj, image_adj, text_adj, audio_adj
            )
        else:
            image_user_cl, image_item_cl, text_user_cl, text_item_cl = self.forward_cl_MM(
                adj, image_adj, text_adj
            )
        self.set_user_item_adj(adj)
        if user_idx is None:
            user_idx = torch.arange(args.user)
        text_user_fused = self.fuse_views(struct_user, text_user_cl, is_user=True)
        text_item_fused = self.fuse_views(struct_item, text_item_cl, is_user=False)
        text_contrastive, text_neg = self.diffuse_view(
            text_user_fused, text_item_fused, user_idx, struct_user
        )
        image_user_fused = self.fuse_views(struct_user, image_user_cl, is_user=True)
        image_item_fused = self.fuse_views(struct_item, image_item_cl, is_user=False)
        image_contrastive, image_neg = self.diffuse_view(
            image_user_fused, image_item_fused, user_idx, struct_user
        )
        if audio_adj is not None:
            audio_user_fused = self.fuse_views(struct_user, audio_user_cl, is_user=True)
            audio_item_fused = self.fuse_views(struct_item, audio_item_cl, is_user=False)
            audio_contrastive, audio_neg = self.diffuse_view(
                audio_user_fused, audio_item_fused, user_idx, struct_user
            )
            return (
                struct_user.detach(), struct_item.detach(),
                text_user_fused.detach(), text_contrastive, text_neg,
                image_user_fused.detach(), image_contrastive, image_neg,
                audio_user_fused.detach(), audio_contrastive, audio_neg
            )
        else:
            return (
                struct_user.detach(), struct_item.detach(),
                text_user_fused.detach(), text_contrastive, text_neg,
                image_user_fused.detach(), image_contrastive, image_neg
            )

    def forward_cl_MM(self, adj, image_adj, text_adj, audio_adj=None):
        if args.trans == 0:
            image_feats = self.leakyrelu(torch.mm(self.image_embedding, self.image_trans))
            text_feats = self.leakyrelu(torch.mm(self.text_embedding, self.text_trans))
        elif args.trans == 1:
            image_feats = self.image_trans(self.image_embedding)
            text_feats = self.text_trans(self.text_embedding)
        else:
            image_feats = self.leakyrelu(torch.mm(self.image_embedding, self.image_trans))
            text_feats = self.text_trans(self.text_embedding)

        if audio_adj != None:
            if args.trans == 0:
                audio_feats = self.leakyrelu(torch.mm(self.audio_embedding, self.audio_trans))
            else:
                audio_feats = self.audio_trans(self.audio_embedding)

        embedsImage = torch.concat([self.uEmbeds, F.normalize(image_feats)])
        embedsImage = torch.spmm(image_adj, embedsImage)

        embedsText = torch.concat([self.uEmbeds, F.normalize(text_feats)])
        embedsText = torch.spmm(text_adj, embedsText)

        if audio_adj != None:
            embedsAudio = torch.concat([self.uEmbeds, F.normalize(audio_feats)])
            embedsAudio = torch.spmm(audio_adj, embedsAudio)

        embeds1 = embedsImage
        embedsLst1 = [embeds1]
        for gcn in self.gcnLayers:
            embeds1 = gcn(adj, embedsLst1[-1])
            embedsLst1.append(embeds1)
        embeds1 = sum(embedsLst1)

        embeds2 = embedsText
        embedsLst2 = [embeds2]
        for gcn in self.gcnLayers:
            embeds2 = gcn(adj, embedsLst2[-1])
            embedsLst2.append(embeds2)
        embeds2 = sum(embedsLst2)

        if audio_adj != None:
            embeds3 = embedsAudio
            embedsLst3 = [embeds3]
            for gcn in self.gcnLayers:
                embeds3 = gcn(adj, embedsLst3[-1])
                embedsLst3.append(embeds3)
            embeds3 = sum(embedsLst3)
        if audio_adj == None:
            return embeds1[:args.user], embeds1[args.user:], embeds2[:args.user], embeds2[args.user:]
        else:
            return embeds1[:args.user], embeds1[args.user:], embeds2[:args.user], embeds2[args.user:], embeds3[
                                                                                                       :args.user], embeds3[
                                                                                                                    args.user:]
    def forward_MM1(self, adj, image_adj, text_adj, audio_adj=None):
        if args.trans == 0:
            image_feats = self.leakyrelu(torch.mm(self.image_embedding, self.image_trans))
            text_feats = self.leakyrelu(torch.mm(self.text_embedding, self.text_trans))
        elif args.trans == 1:
            image_feats = self.image_trans(self.image_embedding)
            text_feats = self.text_trans(self.text_embedding)
        else:
            image_feats = self.leakyrelu(torch.mm(self.image_embedding, self.image_trans))
            text_feats = self.text_trans(self.text_embedding)

        if audio_adj != None:
            if args.trans == 0:
                audio_feats = self.leakyrelu(torch.mm(self.audio_embedding, self.audio_trans))
            else:
                audio_feats = self.audio_trans(self.audio_embedding)

        weight = self.softmax(self.modal_weight)

        embedsImageAdj = torch.concat([self.uEmbeds, self.iEmbeds])
        embedsImageAdj = torch.spmm(image_adj, embedsImageAdj)

        embedsImage = torch.concat([self.uEmbeds, F.normalize(image_feats)])
        embedsImage = torch.spmm(adj, embedsImage)

        embedsImage_ = torch.concat([embedsImage[:args.user], self.iEmbeds])
        embedsImage_ = torch.spmm(adj, embedsImage_)
        embedsImage += embedsImage_

        embedsTextAdj = torch.concat([self.uEmbeds, self.iEmbeds])
        embedsTextAdj = torch.spmm(text_adj, embedsTextAdj)

        embedsText = torch.concat([self.uEmbeds, F.normalize(text_feats)])
        embedsText = torch.spmm(adj, embedsText)

        embedsText_ = torch.concat([embedsText[:args.user], self.iEmbeds])
        embedsText_ = torch.spmm(adj, embedsText_)
        embedsText += embedsText_

        if audio_adj != None:
            embedsAudioAdj = torch.concat([self.uEmbeds, self.iEmbeds])
            embedsAudioAdj = torch.spmm(audio_adj, embedsAudioAdj)

            embedsAudio = torch.concat([self.uEmbeds, F.normalize(audio_feats)])
            embedsAudio = torch.spmm(adj, embedsAudio)

            embedsAudio_ = torch.concat([embedsAudio[:args.user], self.iEmbeds])
            embedsAudio_ = torch.spmm(adj, embedsAudio_)
            embedsAudio += embedsAudio_

        embedsImage += args.ris_adj_lambda * embedsImageAdj
        embedsText += args.ris_adj_lambda * embedsTextAdj
        if audio_adj != None:
            embedsAudio += args.ris_adj_lambda * embedsAudioAdj
        if audio_adj == None:
            embedsModal = weight[0] * embedsImage + weight[1] * embedsText
        else:
            embedsModal = weight[0] * embedsImage + weight[1] * embedsText + weight[2] * embedsAudio

        embeds = embedsModal
        embedsLst = [embeds]
        for gcn in self.gcnLayers:
            embeds = gcn(adj, embedsLst[-1])
            embedsLst.append(embeds)
        embeds = sum(embedsLst)
        embeds = embeds + args.ris_lambda * F.normalize(embedsModal)
        return embeds[:args.user], embeds[args.user:]


    def reg_loss(self):
        ret = 0
        ret += self.uEmbeds.norm(2).square()
        ret += self.iEmbeds.norm(2).square()
        return ret




class GCNLayer(nn.Module):
    def __init__(self):
        super(GCNLayer, self).__init__()

    def forward(self, adj, embeds):
        return torch.spmm(adj, embeds)


class SpAdjDropEdge(nn.Module):
    def __init__(self, keepRate):
        super(SpAdjDropEdge, self).__init__()
        self.keepRate = keepRate

    def forward(self, adj):
        vals = adj._values()
        idxs = adj._indices()
        edgeNum = vals.size()
        mask = ((torch.rand(edgeNum) + self.keepRate).floor()).type(torch.bool)
        newVals = vals[mask] / self.keepRate
        newIdxs = idxs[:, mask]
        return torch.sparse.FloatTensor(newIdxs, newVals, adj.shape)


class Denoise(nn.Module):
    def __init__(self, in_dims, out_dims, emb_size, cond_emb_dim, norm=False, dropout=0.5):
        super(Denoise, self).__init__()
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.time_emb_dim = emb_size
        self.cond_emb_dim = cond_emb_dim
        self.norm = norm

        self.emb_layer = nn.Linear(self.time_emb_dim + self.cond_emb_dim, self.time_emb_dim)
        in_dims_temp = [self.in_dims[0] + self.time_emb_dim] + self.in_dims[1:]
        out_dims_temp = self.out_dims

        self.in_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(in_dims_temp[:-1], in_dims_temp[1:])])
        self.out_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(out_dims_temp[:-1], out_dims_temp[1:])])
        self.drop = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        for layer in self.in_layers:
            size = layer.weight.size()
            std = np.sqrt(2.0 / (size[0] + size[1]))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        for layer in self.out_layers:
            size = layer.weight.size()
            std = np.sqrt(2.0 / (size[0] + size[1]))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

        size = self.emb_layer.weight.size()
        std = np.sqrt(2.0 / (size[0] + size[1]))
        self.emb_layer.weight.data.normal_(0.0, std)
        self.emb_layer.bias.data.normal_(0.0, 0.001)

    def forward(self, x, timesteps, condition=None, mess_dropout=True):
        freqs = torch.exp(-math.log(10000) * torch.arange(start=0, end=self.time_emb_dim // 2, dtype=torch.float32) / (
                self.time_emb_dim // 2)).cuda()
        temp = timesteps[:, None].float() * freqs[None]
        time_emb = torch.cat([torch.cos(temp), torch.sin(temp)], dim=-1)
        if self.time_emb_dim % 2:
            time_emb = torch.cat([time_emb, torch.zeros_like(time_emb[:, :1])], dim=-1)

        emb = time_emb

        if condition is None:
            condition = torch.zeros((x.size(0), self.cond_emb_dim)).cuda()
        emb = torch.cat([emb, condition], dim=-1)
        emb = self.emb_layer(emb)

        if self.norm:
            x = F.normalize(x)
        if mess_dropout:
            x = self.drop(x)
        h = torch.cat([x, emb], dim=-1)
        for i, layer in enumerate(self.in_layers):
            h = layer(h)
            h = torch.tanh(h)
        for i, layer in enumerate(self.out_layers):
            h = layer(h)
            if i != len(self.out_layers) - 1:
                h = torch.tanh(h)

        return h


class GaussianDiffusion(nn.Module):
    def __init__(self, noise_scale, noise_min, noise_max, steps, beta_fixed=True):
        super(GaussianDiffusion, self).__init__()

        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        if noise_scale != 0:
            self.betas = torch.tensor(self.get_betas(), dtype=torch.float64).cuda()
            if beta_fixed:
                self.betas[0] = 0.0001

            self.calculate_for_diffusion()

    def get_betas(self):
        start = self.noise_scale * self.noise_min
        end = self.noise_scale * self.noise_max
        variance = np.linspace(start, end, self.steps, dtype=np.float64)
        alpha_bar = 1 - variance
        betas = []
        betas.append(1 - alpha_bar[0])
        for i in range(1, self.steps):
            betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], 0.999))
        return np.array(betas)

    def calculate_for_diffusion(self):
        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, axis=0).cuda()
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).cuda(), self.alphas_cumprod[:-1]]).cuda()
        self.alphas_cumprod_next = torch.cat([self.alphas_cumprod[1:], torch.tensor([0.0]).cuda()]).cuda()
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)
        self.posterior_variance = (
                self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1].unsqueeze(0), self.posterior_variance[1:]]))
        self.posterior_mean_coef1 = (self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))
        self.posterior_mean_coef2 = (
                (1.0 - self.alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - self.alphas_cumprod))

    def p_sample_conditioned(self, model, x, t, condition=None):
        t_tensor = torch.tensor([t] * x.shape[0]).cuda()
        model_mean, model_log_variance = self.p_mean_variance(model, x, t_tensor, condition)
        if t > 0:
            noise = torch.randn_like(x)
            nonzero_mask = ((t_tensor != 0).float().view(-1, *([1] * (len(x.shape) - 1))))
            x = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
        else:
            x = model_mean
        return x


    def p_sample(self, model, x_start, steps, sampling_noise=False):
        if steps == 0:
            x_t = x_start
        else:
            t = torch.tensor([steps - 1] * x_start.shape[0]).cuda()
            x_t = self.q_sample(x_start, t)
        indices = list(range(self.steps))[::-1]

        for i in indices:
            t = torch.tensor([i] * x_t.shape[0]).cuda()
            model_mean, model_log_variance = self.p_mean_variance(model, x_t, t)
            if sampling_noise:
                noise = torch.randn_like(x_t)
                nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1))))
                x_t = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
            else:
                x_t = model_mean
        return x_t

    def q_sample(self, x_start, t, noise=None):

        if noise is None:
            noise = torch.randn_like(x_start)
        return self._extract_into_tensor(self.sqrt_alphas_cumprod, t,
                                         x_start.shape) * x_start + self._extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise

    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        arr = arr.cuda()
        res = arr[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)


    def p_mean_variance(self, model, x, t, condition=None):
        model_output = model(x, t, condition, False)
        model_variance = self.posterior_variance
        model_log_variance = self.posterior_log_variance_clipped
        model_variance = self._extract_into_tensor(model_variance, t, x.shape)
        model_log_variance = self._extract_into_tensor(model_log_variance, t, x.shape)
        model_mean = (self._extract_into_tensor(self.posterior_mean_coef1, t,
                                                x.shape) * model_output + self._extract_into_tensor(
            self.posterior_mean_coef2, t, x.shape) * x)

        return model_mean, model_log_variance




    def training_losses(self, model, x_start, itmEmbeds, batch_index, model_feats, struct_user):
        batch_size = x_start.size(0)
        ts = torch.randint(0, self.steps, (batch_size,)).long().cuda()
        noise = torch.randn_like(x_start)
        if self.noise_scale != 0:
            x_t = self.q_sample(x_start, ts, noise)
        else:
            x_t = x_start
        model_output = model(x_t, ts)
        mse = self.mean_flat((x_start - model_output) ** 2)
        weight = self.SNR(ts - 1) - self.SNR(ts)
        weight = torch.where((ts == 0), 1.0, weight)
        diff_loss = weight * mse
        target_user_embeds = struct_user[batch_index]
        if model_output.shape[1] != target_user_embeds.shape[1]:
            if not hasattr(self, 'output_adapter'):
                self.output_adapter = nn.Linear(model_output.shape[1], target_user_embeds.shape[1]).cuda()
            adapted_output = self.output_adapter(model_output)
            semantic_loss = self.mean_flat((adapted_output - target_user_embeds) ** 2)
        else:
            semantic_loss = self.mean_flat((model_output - target_user_embeds) ** 2)
        return diff_loss, semantic_loss

    def mean_flat(self, tensor):
        return tensor.mean(dim=list(range(1, len(tensor.shape))))

    def SNR(self, t):
        self.alphas_cumprod = self.alphas_cumprod.cuda()
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])