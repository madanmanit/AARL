from torch.nn import functional as F
def id_loss(logits,labels,label_smoothing=.1): return F.cross_entropy(logits,labels,label_smoothing=label_smoothing)
