from unittest.mock import Mock

import matplotlib.pyplot as plt
import mne
import numpy as np

from sleepeegpy.dashboard import _hypno_psd, _plot_dashboard_topographies
from sleepeegpy.pipeline import GrandSpectralPipe, SpectralPipe


def _pipe(folder, stages):
    folder.mkdir()
    info = mne.create_info(["C3"], sfreq=128, ch_types="eeg")
    samples = np.random.default_rng(42).normal(0, 1e-6, (1, 256 * len(stages)))
    path = folder / "test_raw.fif"
    mne.io.RawArray(samples, info).save(path)
    hypno = folder / "stages.txt"
    np.savetxt(hypno, stages, fmt="%d")
    return SpectralPipe(
        path_to_eeg=path, output_dir=folder, path_to_hypno=hypno, hypno_freq=0.5
    )


def test_missing_stages_do_not_interrupt_other_spectra(tmp_path):
    pipe = _pipe(tmp_path / "night", [0, 2, 2, 3])
    pipe.compute_psd()
    assert set(pipe.psds) == {"Wake", "N2", "N3"}
    assert float(pipe.psds["N2"].info["description"]) == 50

    # Reusing a stage name must not leave a stale result when its mask is empty.
    pipe.compute_psd(sleep_stages={"Wake": 4, "NREM": (1, 2, 3)})
    assert "Wake" not in pipe.psds
    assert float(pipe.psds["NREM"].info["description"]) == 75


def test_group_spectra_only_include_nights_with_that_stage(tmp_path):
    pipes = [_pipe(tmp_path / "a", [0, 2, 2, 2]), _pipe(tmp_path / "b", [0, 2, 4, 4])]
    group = GrandSpectralPipe(pipes=pipes, output_dir=tmp_path)
    group.compute_psd()

    assert set(group.psds) == {"Wake", "N2", "REM"}
    np.testing.assert_allclose(
        group.psds["REM"].get_data(), pipes[1].psds["REM"].get_data(), atol=0
    )
    assert float(group.psds["REM"].info["description"]) == 50
    assert float(group.psds["N2"].info["description"]) == 50
    assert float(pipes[0].psds["N2"].info["description"]) == 75


def test_missing_map_keeps_remaining_stages_in_their_original_panels():
    pipe = Mock(psds={"Wake": object(), "N3": object()})
    fig, axes = plt.subplots(2, 2)
    try:
        _plot_dashboard_topographies(
            pipe,
            "average",
            {"Wake": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4},
            axes,
            [(0, 1), (0, 2), (0, 3), (0, 4)],
        )
        calls = [call.kwargs for call in pipe.plot_topomap.call_args_list]
        assert [call["stage"] for call in calls] == ["Wake", "N3"]
        assert calls[1]["axis"] is axes[1, 0]
        assert calls[1]["topomap_args"]["vlim"] == (0, 3)
        assert "N2" in axes[0, 1].get_title()
        assert "REM" in axes[1, 1].get_title()
        assert not axes[0, 1].axison and not axes[1, 1].axison
    finally:
        plt.close(fig)


def test_no_matching_stage_keeps_the_spectrogram():
    pipe = Mock(psds={}, sf=128)
    pipe.mne_raw.n_times = 128 * 900
    fig, (hypno, psd) = plt.subplots(2)
    try:
        bounds = _hypno_psd(pipe, {"REM": 4}, ["C3"], hypno, psd, None, None, False)
        assert bounds == (None, None)
        pipe.plot_hypnospectrogram.assert_called_once()
        pipe.plot_psds.assert_not_called()
        assert not psd.axison
    finally:
        plt.close(fig)
