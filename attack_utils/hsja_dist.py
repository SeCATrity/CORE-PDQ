from __future__ import absolute_import, division, print_function
import numpy as np
import torch
import time


def hsja_dist(model,
    sample,
    clip_max=1,
    clip_min=0,
    constraint='l2',
    num_iterations=40,
    gamma=50.0,
    target_label=None,
    target_image=None,
    stepsize_search='geometric_progression',
    max_num_evals=1e4,
    init_num_evals=100,
    verbose=True,
    eps=0.005,
    early_stop_patience=10,
    early_stop_l2_budget=1e-3):
    """
    Main algorithm for HopSkipJumpAttack.

    Inputs:
    model: the object that has predict method.

    predict outputs probability scores.

    clip_max: upper bound of the image.

    clip_min: lower bound of the image.

    constraint: choose between [l2, linf].

    num_iterations: number of iterations.

    gamma: used to set binary search threshold theta. The binary search
    threshold theta is gamma / d^{3/2} for l2 attack and gamma / d^2 for
    linf attack.

    target_label: integer or None for nontargeted attack.

    target_image: an array with the same size as sample, or None.

    stepsize_search: choose between 'geometric_progression', 'grid_search'.

    max_num_evals: maximum number of evaluations for estimating gradient (for each iteration).
    This is not the total number of model evaluations for the entire algorithm, you need to
    set a counter of model evaluations by yourself to get that. To increase the total number
    of model evaluations, set a larger num_iterations.

    init_num_evals: initial number of evaluations for estimating gradient.

    early_stop_patience:
        Stop if decision stays True and the best L2 decreases by at most
        early_stop_l2_budget for this many consecutive iterations.

    early_stop_l2_budget:
        Minimum required decrease in best feasible L2 to reset the stagnation counter.

    Output:
    perturbed image.
    """
    # Set parameters
    if constraint == 'l1':
        original_label = model.predict(sample)
    else:
        original_label = np.argmax(model.predict(sample))

    params = {
        'clip_max': clip_max,
        'clip_min': clip_min,
        'shape': sample.shape,
        'original_label': original_label,
        'target_label': target_label,
        'target_image': target_image,
        'constraint': constraint,
        'num_iterations': num_iterations,
        'gamma': gamma,
        'd': int(np.prod(sample.shape)),
        'stepsize_search': stepsize_search,
        'max_num_evals': max_num_evals,
        'init_num_evals': init_num_evals,
        'verbose': verbose,
        'eps': eps
    }

    # Set binary search threshold.
    if params['constraint'] == 'l2':
        params['theta'] = params['gamma'] / (np.sqrt(params['d']) * params['d'])
    else:
        params['theta'] = params['gamma'] / (params['d'] ** 2)

    # Initialize.
    perturbed = initialize(model, sample, params)

    # Project the initialization to the boundary.
    perturbed, dist_post_update = binary_search_batch(
        sample,
        np.expand_dims(perturbed, 0),
        model,
        params
    )

    dist = dist_post_update
    start = time.time()

    # Early-stop tracking
    best_true_dist = np.inf
    stagnation_count = 0

    for j in np.arange(params['num_iterations']):
        params['cur_iter'] = j + 1

        # Choose delta.
        delta = select_delta(params, dist_post_update)

        # Choose number of evaluations.
        num_evals = int(params['init_num_evals'] * np.sqrt(j + 1))
        num_evals = int(min([num_evals, params['max_num_evals']]))

        # Approximate gradient.
        gradf = approximate_gradient(model, perturbed, num_evals, delta, params)
        if params['constraint'] == 'linf':
            update = np.sign(gradf)
        else:
            update = gradf

        # Search step size.
        if params['stepsize_search'] == 'geometric_progression':
            epsilon = geometric_progression_for_stepsize(
                perturbed,
                update,
                dist,
                model,
                params
            )

            # Update the sample.
            perturbed_query = clip_image(
                perturbed + epsilon * update,
                clip_min,
                clip_max
            )

            # Binary search to return to the boundary.
            perturbed_query, dist_post_update = binary_search_batch(
                np.asarray(sample),
                np.asarray(perturbed_query[None]),
                model,
                params
            )

            perturbed = perturbed_query

        elif params['stepsize_search'] == 'grid_search':
            if dist_post_update == 0:
                epsilons = np.logspace(-4, 0, num=100, endpoint=True) * 0.1
            else:
                epsilons = np.logspace(-4, 0, num=100, endpoint=True) * dist_post_update

            epsilons_shape = [100] + len(params['shape']) * [1]
            perturbeds = perturbed + epsilons.reshape(epsilons_shape) * update
            perturbeds = clip_image(perturbeds, params['clip_min'], params['clip_max'])
            idx_perturbed = decision_function(model, perturbeds, params)

            if np.sum(idx_perturbed) > 0:
                perturbed, dist_post_update = binary_search_batch(
                    sample,
                    perturbeds[idx_perturbed],
                    model,
                    params
                )

        # Compute new distance and decision.
        dist = compute_distance(perturbed, sample, constraint='l2')
        decision = decision_function(model, perturbed, params)

        # decision_function may return numpy scalar / numpy array / torch tensor
        if torch.is_tensor(decision):
            decision_bool = bool(decision.item())
        else:
            decision_arr = np.asarray(decision).reshape(-1)
            decision_bool = bool(decision_arr[0])

        # Early stopping logic:
        # only track stagnation when current point is already feasible
        if decision_bool:
            if np.isinf(best_true_dist):
                improvement = np.inf
                best_true_dist = dist
                stagnation_count = 0
            else:
                improvement = best_true_dist - dist
                if improvement > early_stop_l2_budget:
                    best_true_dist = dist
                    stagnation_count = 0
                else:
                    # no meaningful improvement
                    if dist < best_true_dist:
                        best_true_dist = dist
                    stagnation_count += 1
        else:
            stagnation_count = 0

        if verbose:
            print(
                'iteration: {}, decision {} l2 distance {:.4E} stagnation {}/{} Remaining {}'.format(
                    int(j + 1),
                    decision_bool,
                    dist,
                    stagnation_count,
                    early_stop_patience,
                    time.strftime(
                        '%H:%M:%S',
                        time.gmtime(((time.time() - start) / (j + 1)) * (params['num_iterations'] - j + 1))
                    )
                ),
                end='\r'
            )

        if stagnation_count >= early_stop_patience:
            if verbose:
                print(
                    '\nEarly stopped at iteration {}: decision=True and L2 improvement <= {:.4E} '
                    'for {} consecutive iterations.'.format(
                        int(j + 1),
                        early_stop_l2_budget,
                        early_stop_patience
                    )
                )
            break

    if verbose:
        print()

    return perturbed, dist


def choose_highest_dist(sample, perturbeds):
    dists = [compute_distance(sample, pert, constraint='l2') for pert in perturbeds]
    max_idx = np.argmax(dists)
    return perturbeds[max_idx], dists[max_idx]


def decision_function(model, images, params):
    """
    Decision function output 1 on the desired side of the boundary,
    0 otherwise.
    """
    images = clip_image(images, params['clip_min'], params['clip_max'])
    if torch.is_tensor(images):
        if len(images.shape) == 5:
            images = images.squeeze()
        prob = model.predict(images.float())
    else:
        if len(images.shape) == 5:
            images = images.squeeze()
        prob = model.predict(torch.Tensor(images))

    if params['constraint'] == 'l1':
        if params['target_label'] is None:
            return compute_distance(params['original_label'], prob, constraint=params['constraint']) > params['eps']
        else:
            return compute_distance(params['target_label'], prob, constraint=params['constraint']) < params['eps']
    else:
        if params['target_label'] is None:
            return np.argmax(prob, axis=1) != params['original_label']
        else:
            return np.argmax(prob, axis=1) == params['target_label']


def clip_image(image, clip_min, clip_max):
    return np.minimum(np.maximum(clip_min, image), clip_max)


def compute_distance(x_ori, x_pert, constraint='l2'):
    if constraint == 'l2':
        return np.linalg.norm(np.asarray(x_ori, dtype=np.float32) - np.asarray(x_pert, dtype=np.float32))

    elif constraint == 'linf':
        return np.max(np.abs(np.asarray(x_ori, dtype=np.float32) - np.asarray(x_pert, dtype=np.float32)))

    elif constraint == 'l1':
        x_ori = np.asarray(x_ori)
        x_pert = np.asarray(x_pert)

        # Boolean digest case: use Hamming distance
        if x_ori.dtype == np.bool_ or x_pert.dtype == np.bool_:
            x_ori = x_ori.astype(bool)
            x_pert = x_pert.astype(bool)

            if x_ori.ndim == 1:
                ref = x_ori.reshape(1, -1)
            else:
                ref = x_ori.reshape(x_ori.shape[0], -1)

            if x_pert.ndim == 1:
                cand = x_pert.reshape(1, -1)
            else:
                cand = x_pert.reshape(x_pert.shape[0], -1)

            if ref.shape[0] == 1 and cand.shape[0] >= 1:
                d = np.count_nonzero(np.logical_xor(cand, ref), axis=1)
                return d[0] if x_pert.ndim == 1 else d

            if ref.shape[0] == cand.shape[0]:
                d = np.count_nonzero(np.logical_xor(cand, ref), axis=1)
                return d[0] if d.shape[0] == 1 else d

            raise ValueError(f"Shape mismatch for boolean l1 distance: {x_ori.shape} vs {x_pert.shape}")

        if x_pert.ndim == x_ori.ndim:
            return np.abs(x_pert - x_ori).sum()
        else:
            axes = tuple(range(1, x_pert.ndim))
            return np.abs(x_pert - x_ori).sum(axis=axes)


def approximate_gradient(model, sample, num_evals, delta, params):
    clip_max, clip_min = params['clip_max'], params['clip_min']

    noise_shape = [num_evals] + list(params['shape'])
    if params['constraint'] in ['l2', 'l1']:
        rv = np.random.randn(*noise_shape)
    elif params['constraint'] == 'linf':
        rv = np.random.uniform(low=-1, high=1, size=noise_shape)

    rv = rv / np.sqrt(np.sum(rv ** 2, axis=(1, 2, 3), keepdims=True))
    perturbed = sample + delta * rv
    perturbed = clip_image(perturbed, clip_min, clip_max)
    rv = np.asarray(perturbed - sample) / delta

    decisions = decision_function(model, perturbed, params)

    if torch.is_tensor(perturbed):
        if len(perturbed.shape) == 5:
            perturbed = perturbed.squeeze()
        hashes = model.predict(perturbed.float())
    else:
        if len(perturbed.shape) == 5:
            perturbed = perturbed.squeeze()
        hashes = model.predict(torch.Tensor(perturbed))

    img_distances = [
        compute_distance(sample, pert, 'l2')
        for pert in perturbed
    ]
    decision_shape = [len(decisions)] + [1] * len(params['shape'])
    fval = 2 * np.asarray(decisions).astype(float).reshape(decision_shape) - 1.0
    img_distances = np.asarray(img_distances).reshape(decision_shape)

    if np.mean(fval) == 1.0:
        gradf = np.mean(rv, axis=0)
    elif np.mean(fval) == -1.0:
        gradf = -np.mean(rv, axis=0)
    else:
        fval = np.where(fval > 0, fval * img_distances, fval)
        fval -= np.mean(fval)
        gradf = np.mean(fval * rv, axis=0)

    gradf = gradf / np.linalg.norm(gradf)
    return gradf


def project(original_image, perturbed_images, alphas, params):
    alphas_shape = [len(alphas)] + [1] * len(params['shape'])
    alphas = alphas.reshape(alphas_shape)
    if params['constraint'] in ['l2', 'l1']:
        return (1 - alphas) * original_image + alphas * perturbed_images
    elif params['constraint'] == 'linf':
        out_images = clip_image(
            perturbed_images,
            original_image - alphas,
            original_image + alphas
        )
        return out_images


def binary_search_batch(original_image, perturbed_images, model, params):
    """ Binary search to approach the boundar. """

    if model.pool is not None:
        dists_post_update = np.array(model.pool.starmap(
            compute_distance,
            [(original_image, perturbed_image, 'l2') for perturbed_image in perturbed_images]
        ))
    else:
        dists_post_update = np.array([
            compute_distance(original_image, perturbed_image, 'l2')
            for perturbed_image in perturbed_images
        ])

    if params['constraint'] == 'linf':
        highs = dists_post_update
        thresholds = np.minimum(dists_post_update * params['theta'], params['theta'])
    else:
        highs = np.ones(len(perturbed_images))
        thresholds = params['theta']

    lows = np.zeros(len(perturbed_images))

    while np.max((highs - lows) / thresholds) > 1:
        mids = (highs + lows) / 2.0
        mid_images = project(original_image, perturbed_images, mids, params)

        decisions = decision_function(model, mid_images, params)
        lows = np.where(decisions == 0, mids, lows)
        highs = np.where(decisions == 1, mids, highs)

    out_images = project(original_image, perturbed_images, highs, params)

    if model.pool is not None:
        dists = np.array(model.pool.starmap(
            compute_distance,
            [(original_image, out_image, 'l2') for out_image in out_images]
        ))
    else:
        dists = np.array([
            compute_distance(original_image, out_image, 'l2')
            for out_image in out_images
        ])

    if params['target_image']:
        idx = np.argmax(dists)
    else:
        idx = np.argmin(dists)

    dist = dists_post_update[idx]
    out_image = out_images[idx]
    return out_image, dist


def initialize(model, sample, params):
    """
    Efficient Implementation of BlendedUniformNoiseAttack in Foolbox.
    """
    success = 0
    num_evals = 0

    if params['target_image'] is None:
        while num_evals < 1e4:
            random_noise = np.random.uniform(
                params['clip_min'],
                params['clip_max'],
                size=params['shape']
            )
            success = decision_function(model, random_noise[None], params)[0]
            num_evals += 1
            if success:
                print("We initialized")
                break

        if num_evals > (1e4 - 1):
            print('Init failed, using random image, the die has been cast')
            random_noise = np.ones(params['shape'])
            "Use a misclassified image as `target_image`"

        low = 0.0
        high = 1.0
        while high - low > 0.001:
            mid = (high + low) / 2.0
            blended = (1 - mid) * sample + mid * random_noise
            success = decision_function(model, blended[None], params)
            if success:
                high = mid
            else:
                low = mid

        initialization = (1 - high) * sample + high * random_noise

    else:
        initialization = params['target_image']

    return initialization


def geometric_progression_for_stepsize(x, update, dist, model, params, max_tries=100, min_epsilon=1e-10):
    """
    Geometric progression to search for stepsize.
    Keep decreasing stepsize by half until reaching
    the desired side of the boundary, or until the
    maximum number of tries is reached.
    """
    epsilon = 0.01

    def phi(epsilon):
        new = x + epsilon * update
        success = decision_function(model, new, params)
        return success

    num_tries = 0
    while not phi(epsilon):
        epsilon /= 2.0
        num_tries += 1

        if num_tries >= max_tries or epsilon < min_epsilon:
            break

    return epsilon


def select_delta(params, dist_post_update):
    """
    Choose the delta at the scale of distance
    between x and perturbed sample.
    """
    if params['cur_iter'] == 1 or dist_post_update == 0.0:
        delta = 0.001 * (params['clip_max'] - params['clip_min'])
    else:
        if params['constraint'] in ['l2', 'l1']:
            delta = np.sqrt(params['d']) * params['theta'] * dist_post_update
        elif params['constraint'] == 'linf':
            delta = params['d'] * params['theta'] * dist_post_update

    return delta





# from __future__ import absolute_import, division, print_function
# import numpy as np
# import torch
# import time

# def hsja_dist(model, 
# 	sample, 
# 	clip_max = 1, 
# 	clip_min = 0, 
# 	constraint = 'l2', 
# 	num_iterations = 40, 
# 	gamma = 50.0, 
# 	target_label = None, 
# 	target_image = None, 
# 	stepsize_search = 'geometric_progression', 
# 	max_num_evals = 1e4,
# 	init_num_evals = 100,
# 	verbose = True,
# 	eps = 0.005):
# 	"""
# 	Main algorithm for HopSkipJumpAttack.

# 	Inputs:
# 	model: the object that has predict method. 

# 	predict outputs probability scores.

# 	clip_max: upper bound of the image.

# 	clip_min: lower bound of the image.

# 	constraint: choose between [l2, linf].

# 	num_iterations: number of iterations.

# 	gamma: used to set binary search threshold theta. The binary search 
# 	threshold theta is gamma / d^{3/2} for l2 attack and gamma / d^2 for 
# 	linf attack.

# 	target_label: integer or None for nontargeted attack.

# 	target_image: an array with the same size as sample, or None. 

# 	stepsize_search: choose between 'geometric_progression', 'grid_search'.

# 	max_num_evals: maximum number of evaluations for estimating gradient (for each iteration). 
# 	This is not the total number of model evaluations for the entire algorithm, you need to 
# 	set a counter of model evaluations by yourself to get that. To increase the total number 
# 	of model evaluations, set a larger num_iterations. 

# 	init_num_evals: initial number of evaluations for estimating gradient.

# 	Output:
# 	perturbed image.
	
# 	"""
# 	# Set parameters
# 	if constraint == 'l1':
# 		original_label = model.predict(sample)
# 	else:
# 		original_label = np.argmax(model.predict(sample))
# 	params = {'clip_max': clip_max, 'clip_min': clip_min, 
# 				'shape': sample.shape,
# 				'original_label': original_label, 
# 				'target_label': target_label,
# 				'target_image': target_image, 
# 				'constraint': constraint,
# 				'num_iterations': num_iterations, 
# 				'gamma': gamma, 
# 				'd': int(np.prod(sample.shape)), 
# 				'stepsize_search': stepsize_search,
# 				'max_num_evals': max_num_evals,
# 				'init_num_evals': init_num_evals,
# 				'verbose': verbose,
# 				'eps': eps
# 				}

# 	# Set binary search threshold.
# 	if params['constraint'] == 'l2':
# 		params['theta'] = params['gamma'] / (np.sqrt(params['d']) * params['d'])
# 	else:
# 		params['theta'] = params['gamma'] / (params['d'] ** 2)
		
# 	# Initialize.
# 	perturbed = initialize(model, sample, params)

# 	# Project the initialization to the boundary.
# 	perturbed, dist_post_update = binary_search_batch(sample, 
# 		np.expand_dims(perturbed, 0), 
# 		model, 
# 		params)
# 	# perturbed = sample

# 	dist = dist_post_update
# 	# dist_post_update = dist
# 	start = time.time()
# 	for j in np.arange(params['num_iterations']):
# 		params['cur_iter'] = j + 1
# 		# Choose delta.
# 		delta = select_delta(params, dist_post_update)

# 		# Choose number of evaluations.
# 		num_evals = int(params['init_num_evals'] * np.sqrt(j+1))
# 		num_evals = int(min([num_evals, params['max_num_evals']]))

# 		# approximate gradient.
# 		gradf = approximate_gradient(model, perturbed, num_evals, 
# 			delta, params)
# 		if params['constraint'] == 'linf':
# 			update = np.sign(gradf)
# 		else:
# 			update = gradf

# 		# search step size.
# 		if params['stepsize_search'] == 'geometric_progression':
# 			# find step size.
# 			epsilon = geometric_progression_for_stepsize(perturbed, 
# 				update, dist, model, params)
			
# 			# Update the sample. 
# 			perturbed_query = clip_image(perturbed + epsilon * update, 
# 				clip_min, clip_max)
# 			# Binary search to return to the boundary. 
# 			perturbed_query, dist_post_update = binary_search_batch(np.asarray(sample), 
# 				np.asarray(perturbed_query[None]), model, params)
# 			##nmf our gradient estimation works anywhere
# 			# if dist_post_update < dist:
# 			# 	perturbed = perturbed_query
# 			perturbed = perturbed_query
		
# 		elif params['stepsize_search'] == 'grid_search':
# 			# Grid search for stepsize.
# 			if dist_post_update == 0:
# 				epsilons = np.logspace(-4, 0, num=100, endpoint = True) * 0.1
# 			else:
# 				epsilons = np.logspace(-4, 0, num=100, endpoint = True) * dist_post_update
# 			# epsilons = np.logspace(-4, 0, num=100, endpoint = True) * 0.1
# 			epsilons_shape = [100] + len(params['shape']) * [1]
# 			perturbeds = perturbed + epsilons.reshape(epsilons_shape) * update
# 			perturbeds = clip_image(perturbeds, params['clip_min'], params['clip_max'])
# 			idx_perturbed = decision_function(model, perturbeds, params)
# 			# if np.sum(idx_perturbed) > 0:
# 			# 	perturbed, dist_post_update = choose_highest_dist(sample, perturbeds[idx_perturbed])
# 			if np.sum(idx_perturbed) > 0:
# 				# Select the perturbation that yields the minimum distance # after binary search.
# 				perturbed, dist_post_update = binary_search_batch(sample, 
# 					perturbeds[idx_perturbed], model, params)
# 			# breakpoint()
			

# 		# compute new distance.
# 		dist = compute_distance(perturbed, sample, constraint='l2')
# 		decision = decision_function(model, perturbed, params)
# 		if verbose:
# 			print('iteration: {}, decision {} l2 distance {:.4E} Remaining {}'.format(int(j+1), decision.item(), dist, time.strftime('%H:%M:%S', time.gmtime(((time.time()-start) / (j+1)) * (params['num_iterations'] - j+1))), end='\r'))
# 	if verbose: print()
	
# 	return perturbed, dist

# def choose_highest_dist(sample, perturbeds):
# 	dists = [compute_distance(sample, pert, constraint='l2') for pert in perturbeds]
# 	max_idx = np.argmax(dists)
# 	return perturbeds[max_idx], dists[max_idx]


# def decision_function(model, images, params):
# 	"""
# 	Decision function output 1 on the desired side of the boundary,
# 	0 otherwise.
# 	"""
# 	images = clip_image(images, params['clip_min'], params['clip_max'])
# 	if torch.is_tensor(images):
# 		if len(images.shape) == 5:
# 			images = images.squeeze()
# 		prob = model.predict(images.float())
		
# 	else:
# 		if len(images.shape) == 5:
# 			images = images.squeeze()
# 		prob = model.predict(torch.Tensor(images))
# 	if params['constraint'] == 'l1':
# 		if params['target_label'] is None:
# 			return compute_distance(params['original_label'], prob, constraint=params['constraint']) > params['eps']
# 		else:
# 			return compute_distance(params['target_label'], prob, constraint=params['constraint']) < params['eps']
# 	else:
# 		if params['target_label'] is None:
# 			return np.argmax(prob, axis = 1) != params['original_label'] 
# 		else:
# 			return np.argmax(prob, axis = 1) == params['target_label']

# def clip_image(image, clip_min, clip_max):
# 	# Clip an image, or an image batch, with upper and lower threshold.
# 	return np.minimum(np.maximum(clip_min, image), clip_max) 


# # def compute_distance(x_ori, x_pert, constraint = 'l2'):
# # 	# Compute the distance between two images.
# # 	if constraint == 'l2':
# # 		return np.linalg.norm(x_ori - np.asarray(x_pert))
# # 	elif constraint == 'linf':
# # 		return np.max(abs(x_ori - x_pert))
# # 	elif constraint == 'l1':
# # 		shape = range(len(x_pert.shape))
# # 		return np.abs(x_pert - x_ori).sum(axis=tuple(shape[1:]))

# def compute_distance(x_ori, x_pert, constraint='l2'):
#     if constraint == 'l2':
#         return np.linalg.norm(np.asarray(x_ori, dtype=np.float32) - np.asarray(x_pert, dtype=np.float32))

#     elif constraint == 'linf':
#         return np.max(np.abs(np.asarray(x_ori, dtype=np.float32) - np.asarray(x_pert, dtype=np.float32)))

#     elif constraint == 'l1':
#         x_ori = np.asarray(x_ori)
#         x_pert = np.asarray(x_pert)

#         # Boolean digest case: use Hamming distance
#         if x_ori.dtype == np.bool_ or x_pert.dtype == np.bool_:
#             x_ori = x_ori.astype(bool)
#             x_pert = x_pert.astype(bool)

#             # flatten digest dimensions, preserve batch if present
#             if x_ori.ndim == 1:
#                 ref = x_ori.reshape(1, -1)
#             else:
#                 ref = x_ori.reshape(x_ori.shape[0], -1)

#             if x_pert.ndim == 1:
#                 cand = x_pert.reshape(1, -1)
#             else:
#                 cand = x_pert.reshape(x_pert.shape[0], -1)

#             # common case: reference is one digest, candidates is a batch
#             if ref.shape[0] == 1 and cand.shape[0] >= 1:
#                 d = np.count_nonzero(np.logical_xor(cand, ref), axis=1)
#                 return d[0] if x_pert.ndim == 1 else d

#             # one-to-one case
#             if ref.shape[0] == cand.shape[0]:
#                 d = np.count_nonzero(np.logical_xor(cand, ref), axis=1)
#                 return d[0] if d.shape[0] == 1 else d

#             raise ValueError(f"Shape mismatch for boolean l1 distance: {x_ori.shape} vs {x_pert.shape}")

#         # Non-boolean fallback: ordinary L1 difference
#         if x_pert.ndim == x_ori.ndim:
#             return np.abs(x_pert - x_ori).sum()
#         else:
#             axes = tuple(range(1, x_pert.ndim))
#             return np.abs(x_pert - x_ori).sum(axis=axes)


# def approximate_gradient(model, sample, num_evals, delta, params):
# 	clip_max, clip_min = params['clip_max'], params['clip_min']

# 	# Generate random vectors.
# 	noise_shape = [num_evals] + list(params['shape'])
# 	if params['constraint'] in ['l2', 'l1']:
# 		rv = np.random.randn(*noise_shape)
# 	elif params['constraint'] == 'linf':
# 		rv = np.random.uniform(low = -1, high = 1, size = noise_shape)

# 	rv = rv / np.sqrt(np.sum(rv ** 2, axis = (1,2,3), keepdims = True))
# 	perturbed = sample + delta * rv
# 	perturbed = clip_image(perturbed, clip_min, clip_max)
# 	rv = np.asarray(perturbed - sample) / delta
# 	# query the model.
# 	decisions = decision_function(model, perturbed, params)
# 	if torch.is_tensor(perturbed):
# 		if len(perturbed.shape) == 5:
# 			perturbed = perturbed.squeeze()
# 		hashes = model.predict(perturbed.float())
# 	else:
# 		if len(perturbed.shape) == 5:
# 			perturbed = perturbed.squeeze()
# 		hashes = model.predict(torch.Tensor(perturbed))
# 	img_distances = [compute_distance(
# 		sample, 
# 		pert, 
# 		'l2'
# 	) for pert in perturbed]
# 	decision_shape = [len(decisions)] + [1] * len(params['shape'])
# 	fval = 2 * np.asarray(decisions).astype(float).reshape(decision_shape) - 1.0
# 	img_distances = np.asarray(img_distances).reshape(decision_shape)
# 	# Baseline subtraction (when fval differs)
# 	if np.mean(fval) == 1.0: # label changes. 
# 		gradf = np.mean(rv, axis = 0)
# 	elif np.mean(fval) == -1.0: # label not change.
# 		gradf = - np.mean(rv, axis = 0)
# 	else:
# 		fval = np.where(fval > 0, fval * img_distances, fval)
# 		fval -= np.mean(fval)
# 		gradf = np.mean(fval * rv, axis = 0) 
# 	# Get the gradient direction.
# 	gradf = gradf / np.linalg.norm(gradf)
# 	return gradf


# def project(original_image, perturbed_images, alphas, params):
# 	alphas_shape = [len(alphas)] + [1] * len(params['shape'])
# 	alphas = alphas.reshape(alphas_shape)
# 	if params['constraint'] in ['l2', 'l1']:
# 		return (1-alphas) * original_image + alphas * perturbed_images
# 	elif params['constraint'] == 'linf':
# 		out_images = clip_image(
# 			perturbed_images, 
# 			original_image - alphas, 
# 			original_image + alphas
# 			)
# 		return out_images


# def binary_search_batch(original_image, perturbed_images, model, params):
# 	""" Binary search to approach the boundar. """

# 	# Compute distance between each of perturbed image and original image.
	
# 	# dists_post_update = np.array([
# 	# 		compute_distance(
# 	# 			original_image, 
# 	# 			perturbed_image, 
# 	# 			'l2'
# 	# 		) 
# 	# 		for perturbed_image in perturbed_images])
# 	if model.pool is not None:
# 		dists_post_update = np.array(model.pool.starmap(
# 			compute_distance,
# 			[(original_image, perturbed_image, 'l2') for perturbed_image in perturbed_images]
# 		))
# 	else:
# 		dists_post_update = np.array([compute_distance(
# 			original_image, perturbed_image, 'l2') for perturbed_image in perturbed_images])
# 	# Choose upper thresholds in binary searchs based on constraint.
# 	if params['constraint'] == 'linf':
# 		highs = dists_post_update
# 		# Stopping criteria.
# 		thresholds = np.minimum(dists_post_update * params['theta'], params['theta'])
# 	else:
# 		highs = np.ones(len(perturbed_images))
# 		thresholds = params['theta']

# 	lows = np.zeros(len(perturbed_images))

# 	# Call recursive function. 
# 	while np.max((highs - lows) / thresholds) > 1:
# 		# projection to mids.
# 		mids = (highs + lows) / 2.0
# 		mid_images = project(original_image, perturbed_images, mids, params)

# 		# Update highs and lows based on model decisions.
# 		decisions = decision_function(model, mid_images, params)
# 		lows = np.where(decisions == 0, mids, lows)
# 		highs = np.where(decisions == 1, mids, highs)

# 	out_images = project(original_image, perturbed_images, highs, params)

# 	# Compute distance of the output image to select the best choice. 
# 	# (only used when stepsize_search is grid_search.)
# 	if model.pool is not None:
# 		dists = np.array(model.pool.starmap(
# 			compute_distance,
# 			[(original_image, out_image, 'l2') for out_image in out_images]
# 		))
# 	else:
# 		dists = np.array([compute_distance(
# 			original_image, out_image, 'l2') for out_image in out_images])
	
# 	if params['target_image']:
# 		idx = np.argmax(dists)
# 	else:
# 		idx = np.argmin(dists)
# 	# idx = np.argmin(dists)
# 	dist = dists_post_update[idx]
# 	out_image = out_images[idx]
# 	return out_image, dist


# def initialize(model, sample, params):
# 	""" 
# 	Efficient Implementation of BlendedUniformNoiseAttack in Foolbox.
# 	"""
# 	success = 0
# 	num_evals = 0

# 	if params['target_image'] is None:
# 		# Find a misclassified random noise.
# 		while num_evals < 1e4:
# 			random_noise = np.random.uniform(params['clip_min'], 
# 				params['clip_max'], size = params['shape'])
# 			success = decision_function(model,random_noise[None], params)[0]
# 			num_evals += 1
# 			if success:
# 				print("We initialized")
# 				break
# 			# assert num_evals < 1e4,"Initialization failed! "
# 		if num_evals > (1e4 - 1):
# 			print('Init failed, using random image, the die has been cast')
# 			random_noise = np.ones(params['shape'])
# 			"Use a misclassified image as `target_image`" 


# 		# Binary search to minimize l2 distance to original image.
# 		low = 0.0
# 		high = 1.0
# 		while high - low > 0.001:
# 			mid = (high + low) / 2.0
# 			blended = (1 - mid) * sample + mid * random_noise 
# 			success = decision_function(model, blended[None], params)
# 			if success:
# 				high = mid
# 			else:
# 				low = mid

# 		initialization = (1 - high) * sample + high * random_noise 

# 	else:
# 		initialization = params['target_image']

# 	return initialization


# # def geometric_progression_for_stepsize(x, update, dist, model, params):
# # 	"""
# # 	Geometric progression to search for stepsize.
# # 	Keep decreasing stepsize by half until reaching 
# # 	the desired side of the boundary,
# # 	"""
# # 	epsilon = 0.01
	
# # 	def phi(epsilon):
# # 		new = x + epsilon * update
# # 		success = decision_function(model, new, params)
# # 		#breakpoint()
# # 		return success
# # 	while not phi(epsilon):
# # 		epsilon /= 2.0

# # 	return epsilon

# def geometric_progression_for_stepsize(x, update, dist, model, params, max_tries=100, min_epsilon=1e-10):
# 	"""
# 	Geometric progression to search for stepsize.
# 	Keep decreasing stepsize by half until reaching
# 	the desired side of the boundary, or until the
# 	maximum number of tries is reached.
# 	"""
# 	epsilon = 0.01
	
# 	def phi(epsilon):
# 		new = x + epsilon * update
# 		success = decision_function(model, new, params)
# 		return success

# 	num_tries = 0
# 	while not phi(epsilon):
# 		epsilon /= 2.0
# 		num_tries += 1

# 		if num_tries >= max_tries or epsilon < min_epsilon:
# 			break

# 	return epsilon

# def select_delta(params, dist_post_update):
# 	""" 
# 	Choose the delta at the scale of distance 
# 	between x and perturbed sample. 

# 	"""
# 	if params['cur_iter'] == 1 or dist_post_update == 0.0:
# 		delta = 0.001 * (params['clip_max'] - params['clip_min'])
# 	else:
# 		if params['constraint'] in ['l2', 'l1']:
# 			delta = np.sqrt(params['d']) * params['theta'] * dist_post_update
# 		elif params['constraint'] == 'linf':
# 			delta = params['d'] * params['theta'] * dist_post_update	

# 	return delta


