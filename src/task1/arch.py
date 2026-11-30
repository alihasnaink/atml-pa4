"""Names of the eligible projections in a Qwen2 decoder block and how they share inputs."""

PROJ = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
        'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
SHORT = {p: p.split('.')[-1].replace('_proj', '') for p in PROJ}          # q k v o gate up down
SHORT_NAMES = [SHORT[p] for p in PROJ]

# Projections reading the same activation share one statistics key.
IN_KEY = {'self_attn.q_proj': 'attn_in', 'self_attn.k_proj': 'attn_in', 'self_attn.v_proj': 'attn_in',
          'self_attn.o_proj': 'o_in', 'mlp.gate_proj': 'mlp_in', 'mlp.up_proj': 'mlp_in',
          'mlp.down_proj': 'down_in'}
KEY_MOD = {'attn_in': 'self_attn.q_proj', 'o_in': 'self_attn.o_proj', 'mlp_in': 'mlp.gate_proj',
           'down_in': 'mlp.down_proj'}
# AWQ scale groups (one per shared input).
GROUPS = [('attn_in', PROJ[0:3]), ('o_in', PROJ[3:4]), ('mlp_in', PROJ[4:6]), ('down_in', PROJ[6:7])]


def K(li, p):
    """Key of projection p in block li, e.g. '3.gate'."""
    return f'{li}.{SHORT[p]}'


def get_w(layer, p):
    return layer.get_submodule(p).weight
