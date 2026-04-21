from re import L
import torch
from torch.distributions.multivariate_normal import MultivariateNormal
from .tools import threaded_batch_hash
from torch.nn import MSELoss
import numpy as np
class hash_fitness():
    def __init__(self, hash_fn, tgt_hash, start_image, threshold = 5, dist_function=torch.nn.L1Loss(reduction='none'), image_shape = (3, 400,400), writer=None, write_freq=50, counter=0):
        self.hash_fn = hash_fn
        self.tgt_hash = tgt_hash
        self.threshold = threshold
        self.dist = dist_function
        self.image_shape = image_shape
        self.reduction = 'sum'
        self.writer = writer
        self.write_freq = write_freq
        self.counter = counter
        self.start_image = start_image

    def calc_fitness(self, att_hashes):
        tgt_hash_stack = torch.stack([self.tgt_hash] * att_hashes.shape[1], 1)
        per_pixel_distances = self.dist(att_hashes, tgt_hash_stack)
        axis_to_use = tuple(range(len(per_pixel_distances.shape))[-3:])
        if self.reduction == 'sum':
            fitness = per_pixel_distances.sum(axis=axis_to_use)
        elif self.reduction == 'mean':
            total_values = torch.numel(per_pixel_distances[0,0])
            fitness = per_pixel_distances.sum(axis=axis_to_use) / total_values
        # if normalize:
        #     fitness -= torch.stack([((torch.abs(fitness.mean(axis=1)) != 1) * fitness.mean(axis=1))] * att_hashes.shape[1], 1)
        return fitness.squeeze()

    def get_attack_hashes(self, perturbed):
        # if not hasattr(self, 'prev_grad_avg'):
        #     self.prev_grad_avg = torch.zeros(att_imgs.shape[-3:]).to(att_imgs.device)
        # perturbed = torch.clamp(torch.stack([att_imgs] * randv.shape[1], 1) + (self.delta * randv), 0, 1)
        att_hashes = threaded_batch_hash(self.hash_fn, perturbed)
        return att_hashes

    def __call__(self, x):
        x_copy = torch.clamp(torch.tensor(x.reshape([1, x.shape[0]] + list(self.image_shape)), dtype=torch.float32), 0, 1).to(self.tgt_hash.device)
        att_hashes = self.get_attack_hashes(x_copy)
        fitness = self.calc_fitness(att_hashes)
        if (fitness < self.threshold).sum() > 0:
            fitness = torch.zeros(fitness.shape)
        
        # write out
        write_freq = self.write_freq if self.counter > 20 else 1
        if self.writer and self.counter % write_freq == 0:
            self.writer.add_scalar('hash_dist', fitness.min(), self.counter+1) # plus 1 because the update hasn't occurred yet but this is the hash distance as the loss for next update
            self.writer.add_image('col_gen', x_copy[0, torch.argmin(fitness)], self.counter)
            self.writer.add_scalar('l2_from_start', torch.dist(self.start_image.squeeze(), x_copy[0, torch.argmin(fitness)], p=2), self.counter)
            self.writer.flush()
        self.counter += 1
        return np.asarray(fitness.cpu())



class BBGradBase():
    def __init__(self, hash_fn, delta, pool=None, dist_function=torch.nn.L1Loss(reduction='none'), 
            normalize = True, reduction = 'sum', use_momentum=0.5, grad_eps=0.1,
            low_chroma_noise = True, double_grad = True, relative_distances = True):
        self.hash_fn = hash_fn
        self.delta = delta
        self.pool = pool
        self.dist = dist_function
        self.mse = MSELoss(reduction='none')

        # Grad params
        self.reduction = reduction
        self.normalize = normalize
        self.grad_eps = grad_eps

        #Momentum params
        self.use_momentum = use_momentum
        self.counter = 0

        if not relative_distances: return NotImplementedError('non-relative distances not implemented')
        self.low_chroma_noise = low_chroma_noise
        self.double_grad = double_grad

    def draw_random_sample(self, att_img, num_evals):
        if self.double_grad: num_evals //= 2
        noise_shape = [att_img.shape[0], num_evals, 1] + list(att_img.shape[2:]) if self.low_chroma_noise else [att_img.shape[0], num_evals] + list(att_img.shape[1:])
        randv = torch.randn(noise_shape, device=att_img.device)
        randv = randv / torch.sqrt(torch.sum(randv**2, (-1, -2, -3), keepdim=True))
        if self.double_grad: randv = torch.cat([randv, -randv], dim=1)
        return randv

    def get_attack_hashes(self, att_imgs, randv):
        if not hasattr(self, 'prev_grad_avg'):
            self.prev_grad_avg = torch.zeros(att_imgs.shape[-3:]).to(att_imgs.device)
        perturbed = torch.clamp(torch.stack([att_imgs] * randv.shape[1], 1) + (self.delta * randv), 0, 1)
        att_hashes = threaded_batch_hash(self.hash_fn, perturbed, self.pool)
        return att_hashes

    def calc_fitness(self, tgt_hash, att_hashes, normalize=True):
        tgt_hash_stack = torch.stack([tgt_hash] * att_hashes.shape[1], 1)
        per_pixel_distances = self.dist(att_hashes, tgt_hash_stack)
        # per_pixel_distances = self.mse(att_hashes, tgt_hash_stack) # use l2 distance between hashes for updates
        axis_to_use = tuple(range(len(per_pixel_distances.shape))[-3:])
        if self.reduction == 'sum':
            fitness = -per_pixel_distances.sum(axis=axis_to_use)
        elif self.reduction == 'mean':
            total_values = torch.numel(per_pixel_distances[0,0])
            fitness = -per_pixel_distances.sum(axis=axis_to_use) / total_values
        if normalize:
            fitness -= torch.stack([((torch.abs(fitness.mean(axis=1)) != 1) * fitness.mean(axis=1))] * att_hashes.shape[1], 1)
        return fitness
       
    def calc_grad(self, fitness, randv):
        fitness = fitness.reshape((fitness.shape[0], fitness.shape[1], 1, 1, 1))
        gradf = (fitness * randv).mean(axis=-4)
        norm = torch.linalg.norm(gradf).unsqueeze(0)
        stacked_norm = norm.unsqueeze(1).unsqueeze(1).expand((gradf.shape))
        norm_w_rand = torch.where(stacked_norm == 0, torch.randn(gradf[0].shape, device=randv.device), gradf)
        return norm_w_rand / torch.linalg.norm(norm_w_rand).unsqueeze(0).unsqueeze(1).unsqueeze(1).expand(gradf.shape)

    def apply_grad(self, att_imgs, grads):
        if self.use_momentum:
            self.prev_grads_avg = ((self.prev_grad_avg * self.counter) + grads) / (self.counter + 1)
            grads =  self.use_momentum * self.prev_grads_avg + (1 - self.use_momentum) * grads
            att_imgs = torch.clamp(att_imgs + (torch.sin(grads) * self.grad_eps), 0, 1)
        else:
            att_imgs = torch.clamp(att_imgs + (torch.sin(grads) * self.grad_eps), 0, 1)
        return att_imgs
        
    def __call__(self, att_imgs, tgt_hash, num_evals):
        orig_att_hash = threaded_batch_hash(self.hash_fn, att_imgs)
        orig_dist = -self.calc_fitness(tgt_hash, orig_att_hash.unsqueeze(1), normalize=False)
        randv = self.draw_random_sample(att_imgs, num_evals)
        att_hashes = self.get_attack_hashes(att_imgs, randv)
        fitness = self.calc_fitness(tgt_hash, att_hashes, normalize=self.normalize)
        grad = self.calc_grad(fitness, randv)
        # import pdb; pdb.set_trace()
        final_imgs = self.apply_grad(att_imgs, grad)
        self.counter += 1
        return final_imgs, orig_dist, orig_att_hash

class NaturalEvolutionStrategy(BBGradBase):
    def __init__(self, hash_fn, delta, pool=None, dist_function=torch.nn.L1Loss(reduction='none'), normalize = True, reduction = 'sum', 
            use_momentum=0.5, grad_eps=0.1, low_chroma_noise=True, double_grad=True, relative_distances=True):
        super().__init__(hash_fn, delta, pool=pool, dist_function=dist_function, normalize = normalize, reduction = reduction, 
                use_momentum=use_momentum, grad_eps=grad_eps, low_chroma_noise=low_chroma_noise, double_grad=double_grad, relative_distances=relative_distances)
        self.fisher_information = None

    def calc_grad(self, fitness, randv):
        # fitness: [B, E]
        # randv:   [B, E, C, H, W]
        fitness = fitness.reshape((fitness.shape[0], fitness.shape[1], 1, 1, 1))
        gradf = (fitness * randv).mean(dim=1)   # [B, C, H, W]

        B, E, C, H, W = randv.shape

        # Build Fisher over the H dimension for each (B,E,C) slice.
        fisher = randv.reshape(B * E * C, H, W)                 # [BEC, H, W]
        fisher = torch.bmm(fisher, fisher.transpose(1, 2))      # [BEC, H, H]
        fisher = fisher.reshape(B, E, C, H, H).mean(dim=1)      # [B, C, H, H]

        gradf = gradf.reshape(B * C, H, W)                      # [BC, H, W]
        fisher = fisher.reshape(B * C, H, H)                    # [BC, H, H]

        eye = torch.eye(H, device=randv.device, dtype=randv.dtype).unsqueeze(0)
        fisher = fisher + 1e-6 * eye

        gradf = torch.bmm(torch.linalg.inv(fisher), gradf)      # [BC, H, W]
        gradf = gradf.reshape(B, C, H, W)                       # [B, C, H, W]

        norm = torch.linalg.vector_norm(gradf, ord=2, dim=(-3, -2, -1), keepdim=True)
        gradf = torch.where(norm == 0, torch.randn_like(gradf), gradf)

        denom = torch.linalg.vector_norm(gradf, ord=2, dim=(-3, -2, -1), keepdim=True).clamp_min(1e-12)
        return gradf / denom

    
        

## Too big of a covariate matrix
# class MultiNormalNes(BBGradBase):
#     def __init__(self, hash_fn, delta, img_shape, pool=None, device='cuda:0'):
#         super().__init__(hash_fn, delta, pool)
#         self.mu = torch.zeros(img_shape[1:],device=device)
#         shape = list(img_shape[1:])
#         cov_shape = []
#         for entry in shape:
#             cov_shape.append(entry)
#             cov_shape.append(entry)
#         self.sigma = torch.zeros(cov_shape, device=device)
    
#     def draw_random_sample(self, att_img, num_evals):
#         #noise_shape = [att_img.shape[0], num_evals, 1] + list(att_img.shape[2:])
#         breakpoint()
#         randv = MultivariateNormal(self.mu, covariance_matrix=self.sigma)
#         randv = randv / torch.sqrt(torch.sum(randv**2, (-1, -2, -3), keepdim=True))
#         randv = torch.cat([randv, -randv], dim=1)
#         return randv

    # def calc_grad(self, fitness, randv):
    #     gradf = (fitness * randv).mean(axis=-4)
    #     norm = torch.linalg.norm(gradf, dim=(-3, -2, -1))
    #     stacked_norm = norm.unsqueeze(1).unsqueeze(1).unsqueeze(1).expand((gradf.shape))
    #     norm_w_rand = torch.where(stacked_norm == 0, torch.randn(gradf[0].shape, device=randv.device), gradf)
    #     return norm_w_rand / torch.linalg.norm(norm_w_rand, 
    #             dim=(-3, -2, -1)).unsqueeze(1).unsqueeze(1).unsqueeze(1).expand(gradf.shape)
