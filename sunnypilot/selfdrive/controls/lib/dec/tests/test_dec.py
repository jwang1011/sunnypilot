"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.sunnypilot.selfdrive.controls.lib.dec.dec import SmoothKalmanFilter, ModeTransitionManager


class TestSmoothKalmanFilter:
  def setup_method(self):
    self.kf = SmoothKalmanFilter()

  def test_initial_state(self):
    """Test that the filter starts uninitialized with default values."""
    assert not self.kf.initialized
    assert self.kf.get_value() is None
    assert self.kf.get_confidence() == 0.0
    assert len(self.kf.history) == 0

  def test_first_measurement_initializes(self):
    """Test that the first measurement initializes the filter."""
    self.kf.add_data(5.0)
    assert self.kf.initialized
    assert self.kf.get_value() == 5.0
    assert self.kf.get_confidence() == 0.1
    assert len(self.kf.history) == 1

  def test_multiple_measurements_smooth(self):
    """Test that multiple measurements are smoothed."""
    self.kf.add_data(10.0)
    self.kf.add_data(10.0)
    self.kf.add_data(10.0)

    value = self.kf.get_value()
    assert value is not None
    assert 9.0 <= value <= 11.0

  def test_confidence_increases_with_stable_measurements(self):
    """Test that confidence increases when measurements are stable."""
    self.kf.add_data(5.0)
    initial_confidence = self.kf.get_confidence()

    for _ in range(5):
      self.kf.add_data(5.0)

    assert self.kf.get_confidence() > initial_confidence

  def test_confidence_decreases_with_varying_measurements(self):
    """Test that confidence decreases when measurements vary significantly."""
    self.kf.add_data(0.0)
    for _ in range(5):
      self.kf.add_data(0.0)

    stable_confidence = self.kf.get_confidence()

    self.kf.add_data(100.0)
    assert self.kf.get_confidence() < stable_confidence

  def test_history_max_size(self):
    """Test that history doesn't exceed max_history."""
    for i in range(20):
      self.kf.add_data(float(i))

    assert len(self.kf.history) == self.kf.max_history

  def test_reset_data(self):
    """Test that reset_data clears the filter state."""
    self.kf.add_data(5.0)
    self.kf.add_data(6.0)
    assert self.kf.initialized

    self.kf.reset_data()

    assert not self.kf.initialized
    assert len(self.kf.history) == 0
    assert self.kf.get_confidence() == 0.0

  def test_custom_parameters(self):
    """Test filter with custom parameters."""
    kf = SmoothKalmanFilter(
      initial_value=10.0,
      measurement_noise=0.5,
      process_noise=0.1,
      alpha=1.1,
      smoothing_factor=0.9
    )
    assert kf.x == 10.0
    assert kf.R == 0.5
    assert kf.Q == 0.1
    assert kf.alpha == 1.1
    assert kf.smoothing_factor == 0.9


class TestModeTransitionManager:
  def setup_method(self):
    self.manager = ModeTransitionManager()

  def test_initial_state(self):
    """Test that the manager starts in ACC mode."""
    assert self.manager.get_mode() == 'acc'
    assert self.manager.mode_confidence['acc'] == 1.0
    assert self.manager.mode_confidence['blended'] == 0.0
    assert not self.manager.emergency_override

  def test_emergency_mode_change(self):
    """Test that emergency mode changes happen immediately."""
    self.manager.request_mode('blended', confidence=1.0, emergency=True)
    assert self.manager.get_mode() == 'blended'
    assert self.manager.emergency_override

  def test_normal_mode_change_requires_duration(self):
    """Test that normal mode changes require minimum duration."""
    self.manager.request_mode('blended', confidence=1.0)
    assert self.manager.get_mode() == 'acc'

    for _ in range(self.manager.min_mode_duration + 1):
      self.manager.update()

    self.manager.request_mode('blended', confidence=1.0)
    assert self.manager.get_mode() == 'blended'

  def test_confidence_accumulation(self):
    """Test that confidence accumulates with repeated requests."""
    initial_blended_confidence = self.manager.mode_confidence['blended']

    self.manager.request_mode('blended', confidence=1.0)
    assert self.manager.mode_confidence['blended'] > initial_blended_confidence

  def test_confidence_decay_on_update(self):
    """Test that confidence decays on each update."""
    self.manager.mode_confidence['blended'] = 0.5
    initial_confidence = self.manager.mode_confidence['blended']

    self.manager.update()
    assert self.manager.mode_confidence['blended'] < initial_confidence

  def test_transition_timeout_decrements(self):
    """Test that transition timeout decrements on update."""
    self.manager.transition_timeout = 10
    self.manager.update()
    assert self.manager.transition_timeout == 9

  def test_mode_duration_increments(self):
    """Test that mode duration increments on update."""
    initial_duration = self.manager.mode_duration
    self.manager.update()
    assert self.manager.mode_duration == initial_duration + 1

  def test_emergency_override_resets_after_time(self):
    """Test that emergency override resets after sufficient time."""
    self.manager.request_mode('blended', confidence=1.0, emergency=True)
    assert self.manager.emergency_override

    for _ in range(25):
      self.manager.update()

    assert not self.manager.emergency_override

  def test_opposing_mode_confidence_decreases(self):
    """Test that requesting one mode decreases confidence in the other."""
    self.manager.mode_confidence['blended'] = 0.5

    self.manager.request_mode('acc', confidence=1.0)
    assert self.manager.mode_confidence['blended'] < 0.5

  def test_hysteresis_prevents_rapid_switching(self):
    """Test that hysteresis prevents rapid mode switching."""
    for _ in range(self.manager.min_mode_duration + 1):
      self.manager.update()

    self.manager.request_mode('blended', confidence=1.0)
    assert self.manager.get_mode() == 'blended'

    self.manager.mode_duration = 0

    self.manager.request_mode('acc', confidence=0.5)
    assert self.manager.get_mode() == 'blended'
