"""Strict identity for the no-save GA4 QSA precast experiment.

Training itself defaults to off.  The experimental launcher instead requires
an explicit value so that a missing environment variable cannot silently
create different behaviour on different nodes or ranks.
"""

ENV = 'QWEN_FLASH_QSA_PRECAST_TEACHER'


def parse_mode(value, *, qsa_mode):
    if type(value) is not str or value not in ('0', '1'):
        raise ValueError('explicit QSA precast mode 0 or 1 required')
    if type(qsa_mode) is not str or qsa_mode not in ('0', '1'):
        raise ValueError('explicit QSA dense implicit mode 0 or 1 required')
    if value == '1' and qsa_mode != '1':
        raise ValueError('QSA precast requires dense implicit mode')
    return value


def expected_from_environment(env, *, qsa_mode, expected_key=None):
    mode = parse_mode(env.get(ENV), qsa_mode=qsa_mode)
    if expected_key is not None and env.get(expected_key) != mode:
        raise ValueError('QSA precast mode differs from authenticated guard')
    return mode
