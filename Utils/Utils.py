import torch as t
import torch.nn.functional as F
from Params import args

def innerProduct(usrEmbeds, itmEmbeds):
	return t.sum(usrEmbeds * itmEmbeds, dim=-1)

def pairPredict(ancEmbeds, posEmbeds, negEmbeds):
	return innerProduct(ancEmbeds, posEmbeds) - innerProduct(ancEmbeds, negEmbeds)

def calcRegLoss(model):
	ret = 0
	for W in model.parameters():
		ret += W.norm(2).square()
	return ret

def calcReward(bprLossDiff, keepRate):
	_, posLocs = t.topk(bprLossDiff, int(bprLossDiff.shape[0] * (1 - keepRate)))
	reward = t.zeros_like(bprLossDiff).cuda()
	reward[posLocs] = 1.0
	return reward

def calcGradNorm(model):
	ret = 0
	for p in model.parameters():
		if p.grad is not None:
			ret += p.grad.data.norm(2).square()
	ret = (ret ** 0.5)
	ret.detach()
	return ret

def contrastLoss(embeds1, embeds2, nodes, temp):
	embeds1 = F.normalize(embeds1, p=2)
	embeds2 = F.normalize(embeds2, p=2)
	pckEmbeds1 = embeds1[nodes]
	pckEmbeds2 = embeds2[nodes]
	nume = t.exp(t.sum(pckEmbeds1 * pckEmbeds2, dim=-1) / temp)
	deno = t.exp(pckEmbeds1 @ embeds2.T / temp).sum(-1)
	return -t.log(nume / deno).mean()


def contrastLoss_with_neg(embeds1, embeds2, extra_negs, nodes, temp):
	embeds1 = F.normalize(embeds1, p=2)
	embeds2 = F.normalize(embeds2, p=2)
	pckEmbeds1 = embeds1[nodes]
	pckEmbeds2 = embeds2[nodes]
	pos_sim = t.sum(pckEmbeds1 * pckEmbeds2, dim=-1) / temp
	nume = t.exp(pos_sim)

	if extra_negs is not None and len(extra_negs) > 0:
		all_neg_embeds = []
		for neg_batch in extra_negs:
			if neg_batch.dim() == 1:
				neg_batch = neg_batch.unsqueeze(1)
			if neg_batch.size(0) != pckEmbeds1.size(0):
				continue

			neg_embeds = embeds2[neg_batch]
			all_neg_embeds.append(neg_embeds)

		if all_neg_embeds:
			all_neg_embeds = t.cat(all_neg_embeds, dim=1)
			neg_sim = t.bmm(pckEmbeds1.unsqueeze(1), all_neg_embeds.transpose(1, 2)).squeeze(1) / temp
			neg_contrast = t.exp(neg_sim).sum(dim=-1)
		else:
			neg_contrast = 0
	else:
		neg_contrast = 0
	memory_neg = t.exp(pckEmbeds1 @ embeds2.T / temp).sum(-1)
	deno = memory_neg + neg_contrast * args.w_neg
	return -t.log(nume / deno).mean()