# Radical
"""What Studio leaves out while something moves, and the picture it keeps and enlarges."""

from unittest import mock

import numpy as np
import pytest

pytest.importorskip("wgpu")
import wgpu

from streets_at_night.gpu.live_picture import (
    FULL_QUALITY,
    ChangeWatch,
    LivePicture,
    MovingQuality,
)
from streets_at_night.gpu.water_frame import MirrorKind

try:
    from streets_at_night.gpu.renderer import get_device

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

_FORMAT = "rgba8unorm"
needs_gpu = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")


def test_get_size_is_smaller_only_when_picked():
    assert MovingQuality().get_size((1600, 900)) == (1200, 675)
    assert FULL_QUALITY.get_size((1600, 900)) == (1600, 900)


@pytest.mark.parametrize("mirror, brightness", [
    (MirrorKind.FULL, 1.0), (MirrorKind.FAST, 1.0), (MirrorKind.FLIPPED, 0.4)])
def test_mirror_brightness_is_only_for_the_flipped_one(mirror, brightness):
    quality = MovingQuality(mirror=mirror, flipped_brightness=0.4)
    assert quality.mirror_brightness == brightness


def test_sharpness_is_only_for_the_smaller_picture():
    assert MovingQuality(smaller_sharpness=0.6).sharpness == 0.6
    assert MovingQuality(is_smaller=False, smaller_sharpness=0.6).sharpness == 0.0
    assert FULL_QUALITY.sharpness == 0.0


def test_is_moving_until_a_moment_after_the_last_change():
    # Arrange
    watch = ChangeWatch()
    frames = [(10.0, "a"), (10.1, "a"), (10.2, "b"), (10.4, "b"), (10.5, "b")]

    # Act
    with mock.patch(
        "streets_at_night.gpu.live_picture.time.perf_counter", side_effect=[at for at, _ in frames]
    ):
        moving = [watch.is_moving(shown) for _, shown in frames]

    # Assert
    assert moving == [True, True, True, True, False]


@needs_gpu
def test_needs_a_new_picture_only_when_it_would_differ():
    picture = LivePicture(_DEVICE, _FORMAT)
    assert [picture.needs(drawn) for drawn in ("a", "a", "b", "a")] == [True, False, True, True]


@needs_gpu
@pytest.mark.parametrize("size", [(64, 4), (32, 2)], ids=["same_size", "enlarged"])
def test_show_fills_the_target_the_right_way_up(size):
    # Arrange: red at the top left
    picture = LivePicture(_DEVICE, _FORMAT)
    encoder = _DEVICE.create_command_encoder()
    render_pass = encoder.begin_render_pass(color_attachments=[{
        "view": picture.get_view(size, 0.0), "clear_value": (0, 0, 1, 1),
        "load_op": "clear", "store_op": "store"}])
    render_pass.end()
    _DEVICE.queue.submit([encoder.finish()])
    module = _DEVICE.create_shader_module(code="""
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
            var corners = array(vec2(-1.0, 1.0), vec2(-1.0, 0.0), vec2(0.0, 1.0),
                                vec2(0.0, 1.0), vec2(-1.0, 0.0), vec2(0.0, 0.0));
            return vec4<f32>(corners[i], 0.0, 1.0);
        }
        @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }""")
    pipeline = _DEVICE.create_render_pipeline(
        layout="auto", vertex={"module": module, "entry_point": "vs"},
        fragment={"module": module, "entry_point": "fs", "targets": [{"format": _FORMAT}]})
    encoder = _DEVICE.create_command_encoder()
    render_pass = encoder.begin_render_pass(color_attachments=[{
        "view": picture.get_view(size, 0.0), "load_op": "load", "store_op": "store"}])
    render_pass.set_pipeline(pipeline)
    render_pass.draw(6)
    render_pass.end()
    _DEVICE.queue.submit([encoder.finish()])
    target = _DEVICE.create_texture(
        size=(64, 4, 1), format=_FORMAT,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)

    # Act
    picture.show(target.create_view())

    # Assert: the corners
    data = _DEVICE.queue.read_texture({"texture": target}, {"bytes_per_row": 256}, (64, 4, 1))
    shown = np.frombuffer(data, dtype=np.uint8).reshape(4, 64, 4)[:, :, :3]
    np.testing.assert_array_equal(shown[0, 0], [255, 0, 0])
    for row, column in ((0, 63), (3, 0), (3, 63)):
        np.testing.assert_array_equal(shown[row, column], [0, 0, 255])


def _show_soft_edge(sharpness: float) -> np.ndarray:
    """Show a picture that goes from dark to light over a few pixels, enlarged.

    Returns:
        (64,) uint8 red values along a row.
    """
    picture = LivePicture(_DEVICE, _FORMAT)
    view = picture.get_view((32, 2), sharpness)
    module = _DEVICE.create_shader_module(code="""
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
            var corners = array(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
            return vec4<f32>(corners[i], 0.0, 1.0);
        }
        @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
            return vec4<f32>(mix(0.2, 0.8, smoothstep(12.0, 20.0, at.x)));
        }""")
    pipeline = _DEVICE.create_render_pipeline(
        layout="auto", vertex={"module": module, "entry_point": "vs"},
        fragment={"module": module, "entry_point": "fs", "targets": [{"format": _FORMAT}]})
    encoder = _DEVICE.create_command_encoder()
    render_pass = encoder.begin_render_pass(color_attachments=[{
        "view": view, "load_op": "clear", "store_op": "store"}])
    render_pass.set_pipeline(pipeline)
    render_pass.draw(3)
    render_pass.end()
    _DEVICE.queue.submit([encoder.finish()])
    target = _DEVICE.create_texture(
        size=(64, 4, 1), format=_FORMAT,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
    picture.show(target.create_view())
    data = _DEVICE.queue.read_texture({"texture": target}, {"bytes_per_row": 256}, (64, 4, 1))
    return np.frombuffer(data, dtype=np.uint8).reshape(4, 64, 4)[1, :, 0].astype(int)


@needs_gpu
def test_sharpness_steepens_an_edge_without_a_ring_around_it():
    # Act
    soft, sharp = _show_soft_edge(0.0), _show_soft_edge(1.0)

    # Assert: darker before the edge and lighter after it, but never past either side
    assert np.abs(sharp - soft).max() >= 3
    assert np.all(sharp[24:30] <= soft[24:30]) and np.all(sharp[34:40] >= soft[34:40])
    assert sharp.min() >= soft.min() - 1 and sharp.max() <= soft.max() + 1
