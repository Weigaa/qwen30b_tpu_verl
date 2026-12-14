import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('forecast_perturbation',ROOT/'tools/forecast_perturbation.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_normal_is_identity():
    original={'x':SimpleNamespace(lengths=(1,2),load=3)}
    assert module.perturb(original,'normal',lambda *a,**k:None) is original


def test_both_tail_and_kv_predictions_perturbed():
    original={'x':SimpleNamespace(lengths=(10.,20.),load=25.)}
    factory=lambda lengths,predicted_tail:SimpleNamespace(lengths=lengths,load=predicted_tail)
    for mode,scale in (('under_0p7',.7),('over_1p3',1.3)):
        result=module.perturb(original,mode,factory)['x']
        assert result.lengths==tuple(scale*x for x in original['x'].lengths)
        assert result.load==scale*25
    assert original['x'].lengths==(10.,20.)


def test_mixed_is_identity_keyed_not_order_keyed():
    keys=[f'prompt-{i}' for i in range(100)]
    first={key:module.factor(key,'mixed') for key in keys}
    second={key:module.factor(key,'mixed') for key in reversed(keys)}
    assert first==second
    assert set(first.values())=={.7,1.3}


def test_guard_calibration_precedes_perturbation():
    source=(ROOT/'tools/build_mode1_length_sorted_e2e_plan.py').read_text()
    main=source[source.index('def main()'):]
    assert main.index('_tail_guard_underestimate_ratio(')<main.index('stats_by_input = perturb(')
