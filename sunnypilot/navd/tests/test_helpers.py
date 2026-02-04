"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import math

from openpilot.sunnypilot.navd.helpers import (
  Coordinate,
  minimum_distance,
  distance_along_geometry,
  string_to_direction,
  maxspeed_to_ms,
  field_valid,
  parse_banner_instructions,
  EARTH_MEAN_RADIUS,
)


class TestCoordinate:
  def test_init(self):
    """Test Coordinate initialization."""
    coord = Coordinate(37.7749, -122.4194)
    assert coord.latitude == 37.7749
    assert coord.longitude == -122.4194
    assert coord.annotations == {}

  def test_from_mapbox_tuple(self):
    """Test creating Coordinate from Mapbox tuple (lon, lat)."""
    coord = Coordinate.from_mapbox_tuple((-122.4194, 37.7749))
    assert coord.latitude == 37.7749
    assert coord.longitude == -122.4194

  def test_as_dict(self):
    """Test converting Coordinate to dictionary."""
    coord = Coordinate(37.7749, -122.4194)
    d = coord.as_dict()
    assert d == {'latitude': 37.7749, 'longitude': -122.4194}

  def test_str_repr(self):
    """Test string representation."""
    coord = Coordinate(37.7749, -122.4194)
    assert str(coord) == 'Coordinate(37.7749, -122.4194)'
    assert repr(coord) == 'Coordinate(37.7749, -122.4194)'

  def test_equality(self):
    """Test Coordinate equality."""
    coord1 = Coordinate(37.7749, -122.4194)
    coord2 = Coordinate(37.7749, -122.4194)
    coord3 = Coordinate(37.7750, -122.4194)

    assert coord1 == coord2
    assert coord1 != coord3
    assert coord1 != "not a coordinate"

  def test_subtraction(self):
    """Test Coordinate subtraction."""
    coord1 = Coordinate(10.0, 20.0)
    coord2 = Coordinate(3.0, 5.0)
    result = coord1 - coord2
    assert result.latitude == 7.0
    assert result.longitude == 15.0

  def test_addition(self):
    """Test Coordinate addition."""
    coord1 = Coordinate(10.0, 20.0)
    coord2 = Coordinate(3.0, 5.0)
    result = coord1 + coord2
    assert result.latitude == 13.0
    assert result.longitude == 25.0

  def test_multiplication(self):
    """Test Coordinate scalar multiplication."""
    coord = Coordinate(10.0, 20.0)
    result = coord * 2.0
    assert result.latitude == 20.0
    assert result.longitude == 40.0

  def test_dot_product(self):
    """Test Coordinate dot product."""
    coord1 = Coordinate(3.0, 4.0)
    coord2 = Coordinate(2.0, 5.0)
    result = coord1.dot(coord2)
    assert result == 26.0

  def test_distance_to_same_point(self):
    """Test distance to same point is zero."""
    coord = Coordinate(37.7749, -122.4194)
    assert coord.distance_to(coord) == 0.0

  def test_distance_to_different_point(self):
    """Test distance calculation between two points."""
    sf = Coordinate(37.7749, -122.4194)
    la = Coordinate(34.0522, -118.2437)
    distance = sf.distance_to(la)
    assert 550000 < distance < 560000

  def test_distance_to_nearby_point(self):
    """Test distance to a nearby point."""
    coord1 = Coordinate(0.0, 0.0)
    coord2 = Coordinate(0.0, 1.0)
    distance = coord1.distance_to(coord2)
    expected = math.radians(1.0) * EARTH_MEAN_RADIUS
    assert abs(distance - expected) < 1000


class TestMinimumDistance:
  def test_point_on_segment(self):
    """Test minimum distance when point is on the segment."""
    a = Coordinate(0.0, 0.0)
    b = Coordinate(0.0, 2.0)
    p = Coordinate(0.0, 1.0)
    distance = minimum_distance(a, b, p)
    assert distance < 1.0

  def test_point_at_endpoint_a(self):
    """Test minimum distance when point is at endpoint a."""
    a = Coordinate(0.0, 0.0)
    b = Coordinate(0.0, 2.0)
    p = Coordinate(0.0, 0.0)
    distance = minimum_distance(a, b, p)
    assert distance < 1.0

  def test_point_perpendicular_to_segment(self):
    """Test minimum distance when point is perpendicular to segment."""
    a = Coordinate(0.0, 0.0)
    b = Coordinate(0.0, 2.0)
    p = Coordinate(1.0, 1.0)
    distance = minimum_distance(a, b, p)
    assert distance > 0

  def test_degenerate_segment(self):
    """Test minimum distance when segment is a point."""
    a = Coordinate(0.0, 0.0)
    b = Coordinate(0.0, 0.0)
    p = Coordinate(1.0, 1.0)
    distance = minimum_distance(a, b, p)
    assert distance == a.distance_to(p)


class TestDistanceAlongGeometry:
  def test_two_point_geometry(self):
    """Test distance along geometry with only two points."""
    geometry = [Coordinate(0.0, 0.0), Coordinate(0.0, 1.0)]
    pos = Coordinate(0.0, 0.5)
    distance = distance_along_geometry(geometry, pos)
    assert distance >= 0

  def test_multi_point_geometry(self):
    """Test distance along geometry with multiple points."""
    geometry = [
      Coordinate(0.0, 0.0),
      Coordinate(0.0, 1.0),
      Coordinate(0.0, 2.0),
      Coordinate(0.0, 3.0),
    ]
    pos = Coordinate(0.0, 1.5)
    distance = distance_along_geometry(geometry, pos)
    assert distance >= 0


class TestStringToDirection:
  def test_left_direction(self):
    """Test parsing left direction."""
    assert string_to_direction('turn left') == 'left'
    assert string_to_direction('left turn') == 'left'

  def test_right_direction(self):
    """Test parsing right direction."""
    assert string_to_direction('turn right') == 'right'
    assert string_to_direction('right turn') == 'right'

  def test_straight_direction(self):
    """Test parsing straight direction."""
    assert string_to_direction('go straight') == 'straight'
    assert string_to_direction('straight ahead') == 'straight'

  def test_slight_left(self):
    """Test parsing slight left direction."""
    assert string_to_direction('slight left') == 'slightLeft'

  def test_slight_right(self):
    """Test parsing slight right direction."""
    assert string_to_direction('slight right') == 'slightRight'

  def test_unknown_direction(self):
    """Test parsing unknown direction."""
    assert string_to_direction('unknown') == 'none'
    assert string_to_direction('') == 'none'


class TestMaxspeedToMs:
  def test_kmh_conversion(self):
    """Test km/h to m/s conversion."""
    maxspeed = {'unit': 'km/h', 'speed': 100.0}
    result = maxspeed_to_ms(maxspeed)
    assert abs(result - 27.78) < 0.1

  def test_mph_conversion(self):
    """Test mph to m/s conversion."""
    maxspeed = {'unit': 'mph', 'speed': 60.0}
    result = maxspeed_to_ms(maxspeed)
    assert abs(result - 26.82) < 0.1


class TestFieldValid:
  def test_valid_field(self):
    """Test field_valid with valid field."""
    dat = {'field1': 'value1', 'field2': 123}
    assert field_valid(dat, 'field1')
    assert field_valid(dat, 'field2')

  def test_missing_field(self):
    """Test field_valid with missing field."""
    dat = {'field1': 'value1'}
    assert not field_valid(dat, 'field2')

  def test_none_field(self):
    """Test field_valid with None value."""
    dat = {'field1': None}
    assert not field_valid(dat, 'field1')


class TestParseBannerInstructions:
  def test_empty_banners(self):
    """Test parsing empty banners."""
    result = parse_banner_instructions([])
    assert result is None

  def test_basic_banner(self):
    """Test parsing basic banner."""
    banners = [{
      'distanceAlongGeometry': 100.0,
      'primary': {
        'text': 'Turn right',
        'type': 'turn',
        'modifier': 'right'
      }
    }]
    result = parse_banner_instructions(banners, distance_to_maneuver=50.0)
    assert result is not None
    assert result['maneuverPrimaryText'] == 'Turn right'
    assert result['maneuverType'] == 'turn'
    assert result['maneuverModifier'] == 'right'
    assert result['showFull']

  def test_banner_with_secondary(self):
    """Test parsing banner with secondary text."""
    banners = [{
      'distanceAlongGeometry': 100.0,
      'primary': {
        'text': 'Turn right',
        'type': 'turn',
        'modifier': 'right'
      },
      'secondary': {
        'text': 'onto Main Street'
      }
    }]
    result = parse_banner_instructions(banners, distance_to_maneuver=50.0)
    assert result['maneuverSecondaryText'] == 'onto Main Street'

  def test_banner_with_lanes(self):
    """Test parsing banner with lane information."""
    banners = [{
      'distanceAlongGeometry': 100.0,
      'primary': {
        'text': 'Turn right',
        'type': 'turn',
        'modifier': 'right'
      },
      'sub': {
        'components': [
          {
            'type': 'lane',
            'active': True,
            'directions': ['right'],
            'active_direction': 'right'
          },
          {
            'type': 'lane',
            'active': False,
            'directions': ['straight', 'left']
          }
        ]
      }
    }]
    result = parse_banner_instructions(banners, distance_to_maneuver=50.0)
    assert 'lanes' in result
    assert len(result['lanes']) == 2
    assert result['lanes'][0]['active']
    assert result['lanes'][0]['activeDirection'] == 'right'

  def test_banner_not_shown_when_far(self):
    """Test that banner is not shown when far from maneuver."""
    banners = [{
      'distanceAlongGeometry': 100.0,
      'primary': {
        'text': 'Turn right'
      }
    }]
    result = parse_banner_instructions(banners, distance_to_maneuver=150.0)
    assert result is not None
    assert not result['showFull']

  def test_multiple_banners_selects_correct_one(self):
    """Test that correct banner is selected from multiple banners."""
    banners = [
      {
        'distanceAlongGeometry': 50.0,
        'primary': {'text': 'First turn'}
      },
      {
        'distanceAlongGeometry': 200.0,
        'primary': {'text': 'Second turn'}
      }
    ]
    result = parse_banner_instructions(banners, distance_to_maneuver=100.0)
    assert result['maneuverPrimaryText'] == 'Second turn'
