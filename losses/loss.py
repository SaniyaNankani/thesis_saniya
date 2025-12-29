import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

def to_one_hot_var(tensor, nClasses, requires_grad=False):

    n, h, w = tensor.size()
    one_hot = tensor.new(n, nClasses, h, w).fill_(0)
    one_hot = one_hot.scatter_(1, tensor.view(n, 1, h, w), 1)
    return Variable(one_hot, requires_grad=requires_grad)


class softIoULoss(nn.Module):
    def __init__(self, n_classes, weight=None, device='cpu', exclude_void=False):
        super(softIoULoss, self).__init__()
        if weight == None:
            self.weights = torch.Tensor([1.0 for _ in range(n_classes)])   
        else:
            self.weights = Variable(weight * weight)
            
        self.weights = self.weights.to(device)
        self.exclude_void = exclude_void
         

    def forward(self, preds, target):
        # inputs => N x Classes x H x W
        # target => N x H x W
        # target_oneHot => N x Classes x H x W
        N, num_classes = preds.shape[0],  preds.shape[1]
        
        # only compute loss on classes occuring in current batch
        batch_classes = torch.unique(target)
        
        # exclude bg from luss func
        if self.exclude_void:
            batch_classes = batch_classes[1:]

        target_oneHot = to_one_hot_var(target, num_classes).float()

        # predicted probabilities for each pixel along channel
        preds = F.softmax(preds, dim=1)

        # Numerator Product
        inter = preds * target_oneHot
        ## Sum over all pixels N x C x H x W => N x C
        inter = inter.view(N, num_classes, -1).sum(2)

        # Denominator
        union = preds + target_oneHot - (preds * target_oneHot)
        ## Sum over all pixels N x C x H x W => N x C
        union = union.view(N, num_classes, -1).sum(2)

        loss = (self.weights * inter + 1e-8) / (self.weights * union + 1e-8)
        
    

        ## Return average loss over classes and batch
        # log smoves gradients 
        # without log, loss might get stuck at 0
        #return -torch.mean(loss)

        return -torch.log(torch.mean(loss[:,batch_classes]))
    
    
def jaccard_loss(true, logits, eps=1e-7):
        """Computes the Jaccard loss, a.k.a the IoU loss.
        Note that PyTorch optimizers minimize a loss. In this
        case, we would like to maximize the jaccard loss so we
        return the negated jaccard loss.
        Args:
            true: a tensor of shape [B, H, W] or [B, 1, H, W].
            logits: a tensor of shape [B, C, H, W]. Corresponds to
                the raw output or logits of the model.
            eps: added to the denominator for numerical stability.
        Returns:
            jacc_loss: the Jaccard loss.
        """
        num_classes = logits.shape[1]
        if num_classes == 1:
            true_1_hot = torch.eye(num_classes + 1)[true.squeeze(1)]
            true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
            true_1_hot_f = true_1_hot[:, 0:1, :, :]
            true_1_hot_s = true_1_hot[:, 1:2, :, :]
            true_1_hot = torch.cat([true_1_hot_s, true_1_hot_f], dim=1)
            pos_prob = torch.sigmoid(logits)
            neg_prob = 1 - pos_prob
            probas = torch.cat([pos_prob, neg_prob], dim=1)
        else:
            true_1_hot = torch.eye(num_classes)[true.squeeze(1)]
            true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
            probas = F.softmax(logits, dim=1)
        true_1_hot = true_1_hot.type(logits.type())
        dims = (0,) + tuple(range(2, true.ndimension()))
        intersection = torch.sum(probas * true_1_hot, dims)
        cardinality = torch.sum(probas + true_1_hot, dims)
        union = cardinality - intersection
        jacc_loss = (intersection / (union + eps)).mean()
        return (1 - jacc_loss)
