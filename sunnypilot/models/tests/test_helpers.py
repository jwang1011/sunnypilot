"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import numpy as np

from openpilot.sunnypilot.models.helpers import (
  is_bundle_version_compatible,
  prepare_inputs,
  CURRENT_SELECTOR_VERSION,
  REQUIRED_MIN_SELECTOR_VERSION,
)


class TestIsBundleVersionCompatible:
  def test_compatible_bundle_at_minimum(self):
    """Test bundle at minimum required version is compatible."""
    bundle = {'minimumSelectorVersion': REQUIRED_MIN_SELECTOR_VERSION}
    assert is_bundle_version_compatible(bundle)

  def test_compatible_bundle_at_current(self):
    """Test bundle at current version is compatible."""
    bundle = {'minimumSelectorVersion': CURRENT_SELECTOR_VERSION}
    assert is_bundle_version_compatible(bundle)

  def test_compatible_bundle_between_versions(self):
    """Test bundle between min and current versions is compatible."""
    if CURRENT_SELECTOR_VERSION > REQUIRED_MIN_SELECTOR_VERSION:
      mid_version = (REQUIRED_MIN_SELECTOR_VERSION + CURRENT_SELECTOR_VERSION) // 2
      bundle = {'minimumSelectorVersion': mid_version}
      assert is_bundle_version_compatible(bundle)

  def test_incompatible_bundle_too_old(self):
    """Test bundle below minimum version is incompatible."""
    bundle = {'minimumSelectorVersion': REQUIRED_MIN_SELECTOR_VERSION - 1}
    assert not is_bundle_version_compatible(bundle)

  def test_incompatible_bundle_too_new(self):
    """Test bundle above current version is incompatible."""
    bundle = {'minimumSelectorVersion': CURRENT_SELECTOR_VERSION + 1}
    assert not is_bundle_version_compatible(bundle)

  def test_missing_version_key(self):
    """Test bundle without minimumSelectorVersion key."""
    bundle = {}
    assert not is_bundle_version_compatible(bundle)

  def test_zero_version(self):
    """Test bundle with zero version."""
    bundle = {'minimumSelectorVersion': 0}
    assert not is_bundle_version_compatible(bundle)


class TestPrepareInputs:
  def test_basic_input_preparation(self):
    """Test basic input preparation from metadata."""
    model_metadata = {
      'input_shapes': {
        'input1': (1, 10),
        'input2': (1, 5, 3),
      }
    }
    inputs = prepare_inputs(model_metadata)

    assert 'input1' in inputs
    assert 'input2' in inputs
    assert inputs['input1'].dtype == np.float32
    assert inputs['input2'].dtype == np.float32
    assert inputs['input1'].shape == (10,)
    assert inputs['input2'].shape == (15,)

  def test_excludes_img_inputs(self):
    """Test that img inputs are excluded."""
    model_metadata = {
      'input_shapes': {
        'input1': (1, 10),
        'img_input': (1, 256, 512, 3),
        'big_img': (1, 128, 256, 3),
      }
    }
    inputs = prepare_inputs(model_metadata)

    assert 'input1' in inputs
    assert 'img_input' not in inputs
    assert 'big_img' not in inputs

  def test_empty_input_shapes(self):
    """Test with empty input shapes."""
    model_metadata = {'input_shapes': {}}
    inputs = prepare_inputs(model_metadata)
    assert inputs == {}

  def test_all_img_inputs(self):
    """Test when all inputs are img inputs."""
    model_metadata = {
      'input_shapes': {
        'img1': (1, 256, 512, 3),
        'img2': (1, 128, 256, 3),
      }
    }
    inputs = prepare_inputs(model_metadata)
    assert inputs == {}

  def test_inputs_are_zeroed(self):
    """Test that all inputs are initialized to zero."""
    model_metadata = {
      'input_shapes': {
        'input1': (1, 10),
      }
    }
    inputs = prepare_inputs(model_metadata)
    assert np.all(inputs['input1'] == 0.0)

  def test_complex_shapes(self):
    """Test with complex multi-dimensional shapes."""
    model_metadata = {
      'input_shapes': {
        'features': (1, 512),
        'state': (1, 2, 256),
        'desire': (1, 100, 8),
      }
    }
    inputs = prepare_inputs(model_metadata)

    assert inputs['features'].shape == (512,)
    assert inputs['state'].shape == (512,)
    assert inputs['desire'].shape == (800,)
