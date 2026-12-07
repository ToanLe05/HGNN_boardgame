"""Network behavior metadata, including explicit defaults for legacy artifacts."""


def network_config(settings):
    """Missing fields mean the historical forward pass, never a silent upgrade."""
    result = dict(settings)
    result.setdefault('hgnn_normalization', 'mean')
    result.setdefault('node_pooling', 'all')
    return result


def validate_behavior(config):
    if config.hgnn_normalization not in ('mean', 'symmetric'):
        raise ValueError('HGNN normalization must be mean or symmetric')
    if config.node_pooling not in ('all', 'masked'):
        raise ValueError('Node pooling must be all or masked')
    if (type(config.sac_critic_warmup) is not int or config.sac_critic_warmup < 0 or
            type(config.sac_min_actor_updates) is not int or config.sac_min_actor_updates < 1):
        raise ValueError('SAC requires nonnegative critic warmup and positive actor budget')
