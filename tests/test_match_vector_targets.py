import numpy as np
import pytest

import xdeps as xd
import xtrack as xt


def make_table(x1, x2):
    return xt.TwissTable(dict(name=np.array(['b1', 'b2']),
                              x=np.array([x1, x2])), col_names=['name', 'x'])


def test_ordered_locations_and_reference():
    line = xt.Line(elements=[xt.Marker()])
    line['a'], line['b'] = 0., 0.
    action = xt.Action(lambda: make_table(line['a'], line['b']))
    reference = make_table(1., 2.)

    def match(bpms):
        return line.match(
            solve=False,
            vary=[xt.Vary('a', step=1e-5), xt.Vary('b', step=1e-5)],
            targets=[action.target('x', at=bpms, value=reference,
                                   weight=[3., 4.], tol=1e-9)])

    opt = match(np.array(['b2', 'b1']))
    assert len(opt.targets) == 1
    status = opt.target_status(ret=True, expand=True)
    np.testing.assert_array_equal(status.component, ['b2', 'b1'])
    np.testing.assert_array_equal(status.target_val, [2., 1.])
    assert status.penalty == pytest.approx(np.hypot(6., 4.))
    response = opt.build_response()
    assert response.rows == ('x[b2]', 'x[b1]')
    np.testing.assert_allclose(response['x'], [[0., 1.], [1., 0.]])
    with pytest.raises(xd.ResponseMismatchError, match='rows'):
        match(['b1', 'b2']).set_response(response.to_dict())
    opt.set_response(response)
    opt.step()
    np.testing.assert_allclose([line['a'], line['b']], [1., 2.])
    assert opt.clone().target_status(ret=True).tol_met[0]


def test_vector_callable_with_saved_reading():
    line = xt.Line(elements=[xt.Marker()])
    line['a'] = 0.
    action = xt.Action(lambda: pytest.fail('Unexpected acquisition'))
    saved = {action: make_table(1., 2.)}
    opt = line.match(
        solve=False, vary=[xt.Vary('a', step=1e-5)],
        targets=[action.target(lambda tw: tw.x[::-1], value=0., weight=1.,
                               tol=1e-6, tag='orbit', labels=['b2', 'b1'])],
        action_results=saved)
    opt.set_response([[2.], [1.]])
    np.testing.assert_allclose(opt.compute_lstsq_step(action_results=saved), [-1.])
    assert line['a'] == 0.
    assert opt.response.rows == ('orbit[b2]', 'orbit[b1]')


@pytest.mark.parametrize('mode', ['step', 'smooth'])
@pytest.mark.parametrize('bound', [xt.GreaterThan, xt.LessThan])
@pytest.mark.parametrize('limit', [1., np.array([0.501, 1., 1.997])])
def test_vector_inequality_matches_scalar_transform(mode, bound, limit):
    line = xt.Line(elements=[xt.Marker()])
    line['a'] = 0.
    values = np.array([0.5, 1., 2.])
    action = xt.Action(lambda: dict(x=values))
    target = action.target('x', bound(limit, mode=mode), tol=1e-6)
    opt = line.match(solve=False, vary=[xt.Vary('a')], targets=[target])
    status = opt.target_status(ret=True, expand=True)
    expected = [bound(b, mode=mode).auxtarget(v)
                for b, v in zip(np.broadcast_to(limit, values.shape), values)]
    np.testing.assert_allclose(status.residue, expected)
    opt.targets[0].freeze()
    values[0] += 1.
    np.testing.assert_allclose(opt.target_status(ret=True, expand=True).residue, [1., 0., 0.])


def test_callable_uses_same_selection_on_reference_and_reading():
    line = xt.Line(elements=[xt.Marker()])
    line['a'] = 0.
    action = xt.Action(lambda: make_table(2., 3.))
    opt = line.match(
        solve=False, vary=[xt.Vary('a')],
        targets=[action.target(lambda tw: tw.x[::-1], value=make_table(1., 3.))])
    status = opt.target_status(ret=True, expand=True)
    np.testing.assert_array_equal(status.residue, [0., 1.])


def test_locations_reject_ambiguous_reference_end_point():
    line = xt.Line(elements=[xt.Marker()])
    line['a'] = 0.
    action = xt.Action(lambda: make_table(1., 2.))
    with pytest.raises(ValueError, match='_end_point'):
        line.match(solve=False, vary=[xt.Vary('a')],
                   targets=[action.target('x', at=['b1', '_end_point'],
                                          value=make_table(1., 2.))])


def test_vector_locations_rejected_before_tpsa_setup():
    line = xt.Line(elements=[xt.Marker()])
    line['a'] = 0.
    with pytest.raises(NotImplementedError, match='scalar targets'):
        line.match(solve=False, vary=[xt.Vary('a')], use_tpsa=True,
                   targets=[xt.Target('x', at=['b1', 'b2'], value=0.)])
