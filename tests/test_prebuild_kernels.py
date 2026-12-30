# copyright ################################# #
# This file is part of the Xtrack Package.    #
# Copyright (c) CERN, 2024.                   #
# ########################################### #
import json
import cffi
import numpy as np
import pytest

import xobjects as xo
import xtrack as xt
from xobjects.test_helpers import allow_kernel_compilation


@pytest.fixture
def with_verbose():
    with xt.settings.override(show_kernel_diagnostics=True):
        yield


@allow_kernel_compilation
def test_prebuild_kernels(mocker, tmp_path, temp_context_default_func, capsys, with_verbose):


    # Set up the temporary kernels directory
    kernel_defs = [
        ("111_test_module", {
            "config": {
                "XTRACK_MULTIPOLE_NO_SYNRAD": True,
                "XTRACK_GLOBAL_XY_LIMIT": 1.0,
                "XFIELDS_BB3D_NO_BEAMSTR": True,
                "XFIELDS_BB3D_NO_BHABHA": True,
            },
            "classes": [
                xt.Drift,
                xt.Cavity,
                xt.Translation,
                xt.DriftSlice,
                xt.DriftSliceCavity,
                xt.MultiElementMonitor,
                xt.ParticlesMonitor,
                xt.ThickSliceCavity,
                xt.ThinSliceCavity,
            ],
        }),
        ("000_test_module", {
            "config": {
                "XTRACK_MULTIPOLE_NO_SYNRAD": True,
                "XTRACK_GLOBAL_XY_LIMIT": 1.0,
                "XFIELDS_BB3D_NO_BEAMSTR": True,
                "XFIELDS_BB3D_NO_BHABHA": True,
            },
            "classes": [
                xt.Drift,
                xt.Translation,
                xt.DriftSlice,
                xt.MultiElementMonitor,
                xt.ParticlesMonitor,
                xt.ThickSliceCavity,
                xt.ThinSliceCavity,
            ],
        }),
    ]

    all_classes = [xt.Cavity, xt.Drift, xt.DriftSlice, xt.DriftSliceCavity,
                   xt.MultiElementMonitor, xt.ParticlesMonitor, xt.ThickSliceCavity,
                   xt.ThinSliceCavity, xt.Translation, xt.Particles, xt.RandomNormal]
    NAME_CLASS_MAP = {cls.__name__: cls for cls in all_classes}


    # Override the definitions with the temporary ones
    mocker.patch('xsuite.kernel_definitions.kernel_definitions', kernel_defs)
    mocker.patch('xsuite.prebuild_kernels.kernel_definitions', kernel_defs)
    # Override the NAME_CLASS_MAP definition as well
    mocker.patch('xsuite.kernel_definitions.NAME_CLASS_MAP', NAME_CLASS_MAP)
    mocker.patch('xsuite.prebuild_kernels.NAME_CLASS_MAP', NAME_CLASS_MAP)
    # We need to change the default location so that loading the kernels works
    mocker.patch('xsuite.prebuild_kernels.PREBUILT_KERNELS_LOCATION',
                 tmp_path)
    mocker.patch('xsuite.PREBUILT_KERNELS_LOCATION',
                 tmp_path)

    # Try regenerating the kernels
    from xsuite.prebuild_kernels import regenerate_kernels
    regenerate_kernels(kernels=['111_test_module', '000_test_module'], location=tmp_path)

    # Check if the expected files were created
    so_file0, = tmp_path.glob('000_test_module_cpu_serial.*.so')
    assert so_file0.exists()
    assert (tmp_path / '000_test_module_cpu_serial.c').exists()
    assert (tmp_path / '000_test_module_cpu_serial.json').exists()

    so_file1, = tmp_path.glob('111_test_module_cpu_serial.*.so')
    assert so_file1.exists()
    assert (tmp_path / '111_test_module_cpu_serial.c').exists()
    assert (tmp_path / '111_test_module_cpu_serial.json').exists()

    # Test that reloading the kernel works, and it's the right one
    cffi_compile = mocker.patch.object(cffi.FFI, 'compile')

    line = xt.Line(elements=[xt.Drift(length=2.0)])

    # Build the tracker on a fresh context, so that the kernel comes from a file
    line.build_tracker(_context=xo.ContextCpu())

    p = xt.Particles(p0c=1e9, px=3e-6)
    line.track(p)

    assert p.x == 6e-6
    assert p.y == 0.0
    cffi_compile.assert_not_called()

    captured = capsys.readouterr()
    assert 'Found suitable prebuilt kernel `111_test_module_cpu_serial`' in captured.out

@allow_kernel_compilation
def test_per_element_prebuild_kernels(mocker, tmp_path, temp_context_default_func):


    # Set up the temporary kernels directory
    kernel_defs = [
        ("test_module_per_elem", {
            "config": {},
            "classes": [
                xt.Drift,
                xt.Cavity,
                xt.Translation,
                xt.DriftSlice,
                xt.DriftSliceCavity,
                xt.MultiElementMonitor,
                xt.ParticlesMonitor,
                xt.ThickSliceCavity,
                xt.ThinSliceCavity,
            ],
            'extra_classes': [xt.Particles, xt.ParticlesMonitor, xt.MultiElementMonitor]
        }),
        ("test_module_per_elem_rand", {
            "config": {},
            "classes": [xt.Marker],
            "extra_classes": [
                xt.RandomNormal,
                xt.Particles,
                xt.ParticlesMonitor,
                xt.MultiElementMonitor,
            ],
        }),
    ]

    all_classes = [xt.Cavity, xt.Drift, xt.DriftSlice, xt.DriftSliceCavity,
                   xt.MultiElementMonitor, xt.ParticlesMonitor, xt.ThickSliceCavity,
                   xt.ThinSliceCavity, xt.Translation, xt.Marker, xt.Particles,
                   xt.RandomNormal]
    NAME_CLASS_MAP = {cls.__name__: cls for cls in all_classes}

    # Override the definitions with the temporary ones
    mocker.patch('xsuite.kernel_definitions.kernel_definitions', kernel_defs)
    mocker.patch('xsuite.prebuild_kernels.kernel_definitions', kernel_defs)
    # Override the NAME_CLASS_MAP definition as well
    mocker.patch('xsuite.kernel_definitions.NAME_CLASS_MAP', NAME_CLASS_MAP)
    mocker.patch('xsuite.prebuild_kernels.NAME_CLASS_MAP', NAME_CLASS_MAP)
    # We need to change the default location so that loading the kernels works
    mocker.patch('xsuite.prebuild_kernels.PREBUILT_KERNELS_LOCATION',
                 tmp_path)
    mocker.patch('xsuite.PREBUILT_KERNELS_LOCATION',
                 tmp_path)

    # Try regenerating the kernels
    from xsuite.prebuild_kernels import regenerate_kernels
    regenerate_kernels(kernels=['test_module_per_elem', 'test_module_per_elem_rand'], location=tmp_path)

    # Check if the expected files were created
    so_file_exists = False
    for path in tmp_path.iterdir():
        if not path.name.startswith('test_module_per_elem_cpu_serial.'):
            continue
        if path.suffix not in ('.so', '.dll', '.dylib', '.pyd'):
            continue
        so_file_exists = True
    assert so_file_exists

    assert (tmp_path / 'test_module_per_elem_cpu_serial.c').exists()
    assert (tmp_path / 'test_module_per_elem_cpu_serial.json').exists()

    # Test that reloading the kernel works
    cffi_compile = mocker.patch.object(cffi.FFI, 'compile')

    drift = xt.Drift(length=2.0)

    p = xt.Particles(p0c=1e9, px=3e-6)
    drift.track(p)

    assert p.x == 6e-6
    assert p.y == 0.0

    rng = xt.RandomNormal()
    n_samples = 100
    samples = rng.generate(n_samples=n_samples, n_seeds=n_samples)
    assert len(samples) == n_samples

    cffi_compile.assert_not_called()


@allow_kernel_compilation
def test_tpsa_prebuild_kernel(mocker, tmp_path, temp_context_default_func):
    import xsuite
    import xsuite.prebuild_kernels as prebuild_kernels
    from xtrack.tpsa import ParticlesTpsa

    mocker.patch.object(prebuild_kernels, 'PREBUILT_KERNELS_LOCATION',
                        tmp_path)
    mocker.patch.object(xsuite, 'PREBUILT_KERNELS_LOCATION', tmp_path)

    prebuild_kernels.regenerate_kernels(
        kernels=['tpsa_base_config'], location=tmp_path, n_threads=0)

    line = xt.Line([
        xt.Drift(length=1.0),
        xt.LimitRectEllipse(max_x=1.0, max_y=1.0, a=1.0, b=1.0),
        xt.Quadrupole(length=1.0, k1=0.2),
    ])
    line.config.XTRACK_MULTIPOLE_NO_SYNRAD = True
    line.build_tracker(_context=xo.ContextCpu(), compile=False)

    cffi_compile = mocker.patch.object(cffi.FFI, 'compile')
    standalone_element = xt.Quadrupole(length=1.0, k1=0.2, _context=xo.ContextCpu())
    standalone_element.track(ParticlesTpsa(truncation_order=1, p0c=1e9))

    particles = ParticlesTpsa(truncation_order=1, p0c=1e9)
    line.track(particles)

    np.testing.assert_allclose(particles.const_part, 0, atol=1e-15)
    line['e2'].track(ParticlesTpsa(truncation_order=1, p0c=1e9))
    cffi_compile.assert_not_called()


def test_context_specific_prebuilt_kernel_selection(mocker, tmp_path):

    kernel_defs = [
        ('test_module', {'config': {}, 'classes': [xt.Drift], 'extra_classes': [xt.Particles]}),
    ]
    drift_tracker_class = xt.Drift._XoStruct
    name_class_map = {
        drift_tracker_class._DressingClass.__name__: drift_tracker_class,
        xt.Particles.__name__: xt.Particles,
    }

    mocker.patch('xsuite.kernel_definitions.kernel_definitions', kernel_defs)
    mocker.patch('xsuite.prebuild_kernels.kernel_definitions', kernel_defs)
    mocker.patch('xsuite.kernel_definitions.NAME_CLASS_MAP', name_class_map)
    mocker.patch('xsuite.prebuild_kernels.NAME_CLASS_MAP', name_class_map)
    mocker.patch('xsuite.prebuild_kernels.PREBUILT_KERNELS_LOCATION', tmp_path)
    mocker.patch('xsuite.PREBUILT_KERNELS_LOCATION', tmp_path)

    versions = {
        'xtrack': xt.__version__,
        'xfields': __import__('xfields').__version__,
        'xcoll': __import__('xcoll').__version__,
        'xobjects': xo.__version__,
    }
    metadata_template = {
        'base_module_name': 'test_module',
        'config': {},
        'tracker_element_classes': [drift_tracker_class._DressingClass.__name__],
        'classes': ['Particles'],
        'versions': versions,
    }

    with (tmp_path / 'test_module_cpu_serial.json').open('w') as fd:
        json.dump({**metadata_template, 'context': 'serial'}, fd)
    with (tmp_path / 'test_module_cpu_openmp.json').open('w') as fd:
        json.dump({**metadata_template, 'context': 'openmp'}, fd)

    from xsuite.prebuild_kernels import _kernel_binary_file, get_suitable_kernel

    _kernel_binary_file('test_module_cpu_serial', tmp_path).touch()
    _kernel_binary_file('test_module_cpu_openmp', tmp_path).touch()

    serial_info = get_suitable_kernel(
        config={},
        tracker_element_classes=[drift_tracker_class],
        classes=[xt.Particles],
        context=xo.ContextCpu(),
    )
    omp_info = get_suitable_kernel(
        config={},
        tracker_element_classes=[drift_tracker_class],
        classes=[xt.Particles],
        context=xo.ContextCpu(omp_num_threads='auto'),
    )

    assert serial_info['module_name'] == 'test_module_cpu_serial'
    assert omp_info['module_name'] == 'test_module_cpu_openmp'


@allow_kernel_compilation
def test_regenerate_kernels_multiple_contexts(mocker, tmp_path, temp_context_default_func):


    kernel_defs = [
        ("test_module", {
            "config": {},
            "classes": [xt.Drift],
            "extra_classes": [xt.ParticlesMonitor, xt.MultiElementMonitor],
        }),
    ]

    mocker.patch('xsuite.kernel_definitions.kernel_definitions', kernel_defs)
    mocker.patch('xsuite.prebuild_kernels.kernel_definitions', kernel_defs)

    from xsuite.prebuild_kernels import regenerate_kernels
    regenerate_kernels(
        kernels=['test_module'],
        location=tmp_path,
        n_threads=0,
        context='serial,openmp',
    )

    assert (tmp_path / 'test_module_cpu_serial.c').exists()
    assert (tmp_path / 'test_module_cpu_serial.json').exists()
    assert (tmp_path / 'test_module_cpu_openmp.c').exists()
    assert (tmp_path / 'test_module_cpu_openmp.json').exists()


def test_cli_kind_argument_accepts_multiple_values(monkeypatch, mocker):
    import xsuite.cli as xsuite_cli

    regenerate_kernels = mocker.patch('xsuite.cli.regenerate_kernels')

    monkeypatch.setattr(
        'sys.argv',
        ['xsuite-prebuild', 'regenerate', '--kind', 'serial,openmp'],
    )

    xsuite_cli.main()

    regenerate_kernels.assert_called_once_with(
        n_threads=None,
        context=('serial', 'openmp'),
    )


def test_clear_kernels_preserves_other_context(tmp_path):

    for filename in (
        'test_module_cpu_serial.json',
        'test_module_cpu_serial.c',
        'test_module_cpu_serial.cpython-311-darwin.so',
        'test_module_cpu_openmp.json',
        'test_module_cpu_openmp.c',
        'test_module_cpu_openmp.cpython-311-darwin.so',
    ):
        (tmp_path / filename).write_text('')

    from xsuite.prebuild_kernels import clear_kernels

    clear_kernels(location=tmp_path, context='openmp')

    assert (tmp_path / 'test_module_cpu_serial.json').exists()
    assert (tmp_path / 'test_module_cpu_serial.c').exists()
    assert (tmp_path / 'test_module_cpu_serial.cpython-311-darwin.so').exists()
    assert not (tmp_path / 'test_module_cpu_openmp.json').exists()
    assert not (tmp_path / 'test_module_cpu_openmp.c').exists()
    assert not (tmp_path / 'test_module_cpu_openmp.cpython-311-darwin.so').exists()
