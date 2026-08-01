from functools import partial
from .vision.vit import VisionTransformer
from .xbert import BertConfig, BertModel, BertLMHeadModel
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class MUMC_VQA(nn.Module):
    def __init__(self,
                 text_encoder=None,
                 text_decoder=None,
                 tokenizer=None,
                 config=None,
                 ):
        super().__init__()

        self.tokenizer = tokenizer

        self.distill = config['distill']

        self.visual_encoder = VisionTransformer(
            img_size=config['image_res'], patch_size=16, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))

        config_encoder = BertConfig.from_json_file(config['bert_config'])
        config_decoder = BertConfig.from_json_file(config['bert_config'])

        self.text_encoder = BertModel.from_pretrained(text_encoder, config=config_encoder, add_pooling_layer=False)

        config_decoder.fusion_layer = 0
        config_decoder.num_hidden_layers = 6
        self.text_decoder = BertLMHeadModel.from_pretrained(text_decoder, config=config_decoder)

        if self.distill:
            self.visual_encoder_m = VisionTransformer(
                img_size=config['image_res'], patch_size=16, embed_dim=768, depth=12, num_heads=12,
                mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
            self.text_encoder_m = BertModel.from_pretrained(text_encoder, config=config_encoder,
                                                            add_pooling_layer=False)
            self.text_decoder_m = BertLMHeadModel.from_pretrained(text_decoder, config=config_decoder)
            self.model_pairs = [[self.visual_encoder, self.visual_encoder_m],
                                [self.text_encoder, self.text_encoder_m],
                                [self.text_decoder, self.text_decoder_m],
                                ]
            self.copy_params()
            self.momentum = 0.995

    def forward(self, image, question, answer=None, alpha=0, k=None, train=True,
                contrastive_weight=0.0, contrastive_temp=0.5, hard_neg=0,
                neg_source='batch'):
        # encode the image once (shared by the generative and ACC branches)
        image_embeds = self.visual_encoder(image)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)
        answer_texts = list(answer) if (train and isinstance(answer, (list, tuple))) else None
        question = self.tokenizer(question, padding='longest', truncation=True, max_length=25, return_tensors="pt").to(image.device)
        answer = self.tokenizer(answer, padding='longest', return_tensors="pt").to(image.device)

        # train
        if train:
            answer_targets = answer.input_ids.masked_fill(answer.input_ids == self.tokenizer.pad_token_id, -100)

            question_output = self.text_encoder(question.input_ids,
                                                attention_mask=question.attention_mask,
                                                encoder_hidden_states=image_embeds,
                                                encoder_attention_mask=image_atts,
                                                return_dict=True)
            if self.distill:
                with torch.no_grad():
                    self._momentum_update()
                    image_embeds_m = self.visual_encoder_m(image)
                    question_output_m = self.text_encoder_m(question.input_ids,
                                                            attention_mask=question.attention_mask,
                                                            encoder_hidden_states=image_embeds_m,
                                                            encoder_attention_mask=image_atts,
                                                            return_dict=True)

                    logits_m = self.text_decoder_m(answer.input_ids,
                                                   attention_mask=answer.attention_mask,
                                                   encoder_hidden_states=question_output_m.last_hidden_state,
                                                   encoder_attention_mask=question.attention_mask,
                                                   return_logits=True,
                                                   )

                answer_output = self.text_decoder(answer.input_ids,
                                                  attention_mask=answer.attention_mask,
                                                  encoder_hidden_states=question_output.last_hidden_state,
                                                  encoder_attention_mask=question.attention_mask,
                                                  labels=answer_targets,
                                                  return_dict=True,
                                                  soft_labels=F.softmax(logits_m, dim=-1),
                                                  alpha=alpha,
                                                  reduction='none',
                                                  )
            else:
                answer_output = self.text_decoder(answer.input_ids,
                                                  attention_mask=answer.attention_mask,
                                                  encoder_hidden_states=question_output.last_hidden_state,
                                                  encoder_attention_mask=question.attention_mask,
                                                  labels=answer_targets,
                                                  return_dict=True,
                                                  reduction='none',
                                                  )
            loss = answer_output.loss
            loss_gen = loss.sum() / image.size(0)   # image.size(0) = batch_size

            # ---- Answer-Contrastive Calibration (ACC) ----
            # Align fine-tuning with the closed-set ranking used at test time:
            # the gold answer's sequence log-likelihood must beat other in-batch
            # answers' log-likelihoods (InfoNCE). contrastive_weight=0 -> exact baseline.
            if contrastive_weight > 0:
                if neg_source == 'global' and getattr(self, '_pool_ids', None) is not None:
                    loss_con = self._global_neg_contrastive(
                        question_output.last_hidden_state, question.attention_mask,
                        answer.input_ids, answer.attention_mask, answer_texts,
                        contrastive_temp)
                elif hard_neg and hard_neg > 0 and getattr(self, '_pool_ids', None) is not None:
                    loss_con = self._confusion_contrastive(
                        question_output.last_hidden_state, question.attention_mask,
                        answer.input_ids, answer.attention_mask, answer_texts,
                        hard_neg, contrastive_temp)
                else:
                    loss_con = self._answer_contrastive(
                        question_output.last_hidden_state, question.attention_mask,
                        answer.input_ids, answer.attention_mask, contrastive_temp)
                loss = loss_gen + contrastive_weight * loss_con
                self.last_gen_loss = float(loss_gen.detach())
                self.last_con_loss = float(loss_con.detach())
            else:
                loss = loss_gen
                self.last_gen_loss = float(loss_gen.detach())
                self.last_con_loss = 0.0
            return loss

        # test
        else:
            question_output = self.text_encoder(question.input_ids,
                                                attention_mask=question.attention_mask,
                                                encoder_hidden_states=image_embeds,
                                                encoder_attention_mask=image_atts,
                                                return_dict=True)
            topk_ids, topk_probs = self.rank_answer(question_output.last_hidden_state, question.attention_mask,
                                                    answer.input_ids, answer.attention_mask, k)

            return topk_ids, topk_probs

    @torch.no_grad()
    def copy_params(self):
        for model_pair in self.model_pairs:
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data.copy_(param.data)  # initialize
                param_m.requires_grad = False  # not update by gradient

    @torch.no_grad()
    def _momentum_update(self):
        for model_pair in self.model_pairs:
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data = param_m.data * self.momentum + param.data * (1. - self.momentum)

    def _answer_contrastive(self, question_states, question_atts, answer_ids, answer_atts, temp):
        """Score every (question_i, answer_j) pair in the batch by the decoder's
        summed-token log-likelihood (the same quantity the test-time ranker sums),
        then apply an InfoNCE loss whose target is the gold answer (the diagonal).

        Negatives are the other answers in the batch; answers identical to the gold
        string are masked out so they are not penalised as negatives.
        """
        B = question_states.size(0)
        Lq = question_states.size(1)
        H = question_states.size(2)
        La = answer_ids.size(1)

        # pair grid: row i = question, column j = answer
        qs_rep = question_states.unsqueeze(1).expand(B, B, Lq, H).reshape(B * B, Lq, H)
        qa_rep = question_atts.unsqueeze(1).expand(B, B, Lq).reshape(B * B, Lq)
        ans_ids = answer_ids.unsqueeze(0).expand(B, B, La).reshape(B * B, La)
        ans_atts = answer_atts.unsqueeze(0).expand(B, B, La).reshape(B * B, La)

        targets = ans_ids.masked_fill(ans_ids == self.tokenizer.pad_token_id, -100)

        out = self.text_decoder(ans_ids,
                                attention_mask=ans_atts,
                                encoder_hidden_states=qs_rep,
                                encoder_attention_mask=qa_rep,
                                labels=targets,
                                return_dict=True,
                                reduction='none')

        nll = out.loss.view(B, B)            # [i, j] = NLL(answer_j | question_i)
        scores = -nll / temp                 # higher = more likely

        # do not treat answers identical to the gold as negatives
        eq = (answer_ids.unsqueeze(0) == answer_ids.unsqueeze(1)).all(dim=2)  # [B, B]
        eye = torch.eye(B, dtype=torch.bool, device=scores.device)
        scores = scores.masked_fill(eq & ~eye, float('-inf'))

        labels = torch.arange(B, device=scores.device)
        return F.cross_entropy(scores, labels)

    def _global_neg_contrastive(self, question_states, question_atts, gold_ids, gold_atts,
                                gold_texts, temp):
        """ACC with negatives sampled randomly from the full answer pool (global negatives)
        rather than the in-batch answers. Uses the same number of negatives as the batch
        size so the loss magnitude is comparable to in-batch ACC.
        gold_texts is used only for false-negative masking (same string as gold).
        """
        device = question_states.device
        if self._pool_ids.device != device:
            self._pool_ids = self._pool_ids.to(device)
            self._pool_atts = self._pool_atts.to(device)
        pool_ids, pool_atts = self._pool_ids, self._pool_atts
        B = question_states.size(0)
        P = pool_ids.size(0)
        pad = self.tokenizer.pad_token_id
        M = B  # same number of negatives as batch size

        # sample M random indices from the pool per question, mask gold duplicates
        gold_norm = [str(t).replace('[SEP]', '').strip() for t in gold_texts]
        neg_ids_list, neg_atts_list = [], []
        for i in range(B):
            # build a mask excluding gold string matches
            valid = torch.ones(P, dtype=torch.bool)
            for idx in self._pool_text_to_idx.get(gold_norm[i], []):
                valid[idx] = False
            valid_idx = valid.nonzero(as_tuple=True)[0]
            perm = torch.randperm(len(valid_idx), device=valid_idx.device)[:M]
            sampled = valid_idx[perm]
            neg_ids_list.append(pool_ids[sampled])
            neg_atts_list.append(pool_atts[sampled])
        neg_ids = torch.stack(neg_ids_list, dim=0)   # [B, M, L]
        neg_atts = torch.stack(neg_atts_list, dim=0)

        # score each negative per question
        neg_ids_flat = neg_ids.reshape(B * M, -1)
        neg_atts_flat = neg_atts.reshape(B * M, -1)
        q_states_rep = question_states.unsqueeze(1).expand(B, M, -1, -1).reshape(B * M, -1, question_states.size(-1))
        q_atts_rep = question_atts.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)

        tgt_neg = neg_ids_flat.masked_fill(neg_ids_flat == pad, -100)
        out_neg = self.text_decoder(neg_ids_flat, attention_mask=neg_atts_flat,
                                    encoder_hidden_states=q_states_rep,
                                    encoder_attention_mask=q_atts_rep,
                                    labels=tgt_neg, return_dict=True, reduction='none')
        neg_scores = -out_neg.loss.view(B, M)   # [B, M]

        # gold score
        tgt_gold = gold_ids.masked_fill(gold_ids == pad, -100)
        out_gold = self.text_decoder(gold_ids, attention_mask=gold_atts,
                                     encoder_hidden_states=question_states,
                                     encoder_attention_mask=question_atts,
                                     labels=tgt_gold, return_dict=True, reduction='none')
        gold_scores = -out_gold.loss   # [B]

        logits = torch.cat([gold_scores.unsqueeze(1), neg_scores], dim=1) / temp
        labels = torch.zeros(B, dtype=torch.long, device=device)
        return F.cross_entropy(logits, labels)

    def set_answer_pool(self, pool_ids, pool_atts, pool_norm_texts):
        """Register the candidate answer list (tokenised as 'pre_answer(a)+eos') used
        for mining hard negatives during Confusion-Calibrated Fine-tuning."""
        self._pool_ids = pool_ids
        self._pool_atts = pool_atts
        self._pool_norm = pool_norm_texts
        self._pool_text_to_idx = {}
        for idx, t in enumerate(pool_norm_texts):
            self._pool_text_to_idx.setdefault(t, []).append(idx)

    def _confusion_contrastive(self, question_states, question_atts, gold_ids, gold_atts,
                               gold_texts, M, temp):
        """Confusion-Calibrated Fine-tuning: instead of random in-batch negatives,
        contrast the gold answer against the answers the current model itself ranks
        highest among the candidate list (its actual confusions for this image),
        mined cheaply by first-token probability (the same pruning the test ranker uses).
        Candidates whose normalised string equals the gold are masked out.
        """
        device = question_states.device
        if self._pool_ids.device != device:
            self._pool_ids = self._pool_ids.to(device)
            self._pool_atts = self._pool_atts.to(device)
        pool_ids, pool_atts = self._pool_ids, self._pool_atts
        B = question_states.size(0)
        P = pool_ids.size(0)
        pad = self.tokenizer.pad_token_id

        # ---- 1) mine top-M hard negatives by first-token probability ----
        start_ids = gold_ids[:, 0:1]  # [B,1] CLS/BOS
        start_out = self.text_decoder(start_ids,
                                       encoder_hidden_states=question_states,
                                       encoder_attention_mask=question_atts,
                                       return_dict=True,
                                       reduction='none')
        first_probs = F.softmax(start_out.logits[:, 0, :], dim=1)   # [B, vocab]
        pool_first = pool_ids[:, 1]                                  # [P]
        cand_first = first_probs.index_select(1, pool_first)        # [B, P]

        # do not mine the gold answer itself (false negatives)
        gold_norm = [str(t).replace('[SEP]', '').strip() for t in gold_texts]
        fn_mask = torch.zeros(B, P, dtype=torch.bool)
        for i, g in enumerate(gold_norm):
            for idx in self._pool_text_to_idx.get(g, []):
                fn_mask[i, idx] = True
        cand_first = cand_first.masked_fill(fn_mask.to(device), -1.0)

        M = min(M, P)
        topm = cand_first.topk(M, dim=1).indices                    # [B, M]

        # ---- 2) score mined negatives under their question (full-sequence) ----
        mined_ids = pool_ids[topm.reshape(-1)]                      # [B*M, Lp]
        mined_atts = pool_atts[topm.reshape(-1)]
        q_states_m = tile(question_states, 0, M)
        q_atts_m = tile(question_atts, 0, M)
        mined_targets = mined_ids.masked_fill(mined_ids == pad, -100)
        mined_out = self.text_decoder(mined_ids,
                                      attention_mask=mined_atts,
                                      encoder_hidden_states=q_states_m,
                                      encoder_attention_mask=q_atts_m,
                                      labels=mined_targets,
                                      return_dict=True,
                                      reduction='none')
        mined_score = -mined_out.loss.view(B, M)                    # [B, M] log-likelihood

        # ---- 3) gold score in the same space ----
        gold_targets = gold_ids.masked_fill(gold_ids == pad, -100)
        gold_out = self.text_decoder(gold_ids,
                                     attention_mask=gold_atts,
                                     encoder_hidden_states=question_states,
                                     encoder_attention_mask=question_atts,
                                     labels=gold_targets,
                                     return_dict=True,
                                     reduction='none')
        gold_score = -gold_out.loss                                 # [B]

        # ---- 4) InfoNCE with the gold as the positive (column 0) ----
        logits = torch.cat([gold_score.unsqueeze(1), mined_score], dim=1) / temp
        labels = torch.zeros(B, dtype=torch.long, device=device)
        return F.cross_entropy(logits, labels)

    def rank_answer(self, question_states, question_atts, answer_ids, answer_atts, k):

        num_ques = question_states.size(0)  # num_ques = batch_size_test
        start_ids = answer_ids[0, 0].repeat(num_ques, 1)  # bos token

        start_output = self.text_decoder(start_ids,
                                         encoder_hidden_states=question_states,
                                         encoder_attention_mask=question_atts,
                                         return_dict=True,
                                         reduction='none')
        logits = start_output.logits[:, 0, :]

        answer_first_token = answer_ids[:, 1]
        prob_first_token = F.softmax(logits, dim=1).index_select(dim=1, index=answer_first_token)

        topk_probs, topk_ids = prob_first_token.topk(k, dim=1)

        input_ids = []
        input_atts = []
        for b, topk_id in enumerate(topk_ids):
            input_ids.append(answer_ids.index_select(dim=0, index=topk_id))
            input_atts.append(answer_atts.index_select(dim=0, index=topk_id))

        input_ids = torch.cat(input_ids, dim=0)
        input_atts = torch.cat(input_atts, dim=0)

        targets_ids = input_ids.masked_fill(input_ids == self.tokenizer.pad_token_id,
                                            -100)

        question_states = tile(question_states, 0, k)
        question_atts = tile(question_atts, 0, k)

        output = self.text_decoder(input_ids,
                                   attention_mask=input_atts,
                                   encoder_hidden_states=question_states,
                                   encoder_attention_mask=question_atts,
                                   labels=targets_ids,
                                   return_dict=True,
                                   reduction='none')

        answer_loss = output.loss
        answer_loss = answer_loss.view(input_ids.size(0), -1)

        # topk_prob: first token probability
        topk_probs = topk_probs.view(-1, 1)
        log_probs = torch.cat([topk_probs.log(), -answer_loss], dim=1)


        log_probs_sum = log_probs.sum(1)
        log_probs_sum = log_probs_sum.view(num_ques, k)
        topk_probs = F.softmax(log_probs_sum, dim=-1)

        # get top-k after re-ranking
        topk_probs, rerank_id = topk_probs.topk(k, dim=1)
        topk_ids = torch.gather(topk_ids, 1, rerank_id)
        return topk_ids, topk_probs


def tile(x, dim, n_tile):
    init_dim = x.size(dim)
    repeat_idx = [1] * x.dim()
    repeat_idx[dim] = n_tile
    x = x.repeat(*(repeat_idx))
    order_index = torch.LongTensor(np.concatenate([init_dim * np.arange(n_tile) + i for i in range(init_dim)]))
    return torch.index_select(x, dim, order_index.to(x.device))
