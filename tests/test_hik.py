"""HIK lifecycle, calibration guards and frame ownership without vendor SDK."""
import ctypes as ct
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import numpy as np
from handeye.camera.hik import HikCamera
from handeye.device_manager import create_camera


def fake_sdk():
    class Details(ct.Structure):
        _fields_ = [('chSerialNumber', ct.c_ubyte * 32)]
    class Special(ct.Union):
        _fields_ = [('stUsb3VInfo', Details), ('stGigEInfo', Details)]
    class Info(ct.Structure):
        _fields_ = [('nTLayerType', ct.c_uint), ('SpecialInfo', Special)]
    info = Info()
    info.nTLayerType = 1
    info.SpecialInfo.stUsb3VInfo.chSerialNumber[:4] = b'TEST'
    nodes = dict(Width=2, Height=2, OffsetX=0, OffsetY=0, TriggerMode=1,
                 ExposureAuto=2, GainAuto=2, ExposureTime=100, Gain=5,
                 AcquisitionFrameRateEnable=False, AcquisitionFrameRate=30)
    camera = Mock()
    for method in ('MV_CC_CreateHandle', 'MV_CC_OpenDevice', 'MV_CC_StartGrabbing',
                   'MV_CC_StopGrabbing', 'MV_CC_CloseDevice', 'MV_CC_DestroyHandle',
                   'MV_CC_FreeImageBuffer'):
        getattr(camera, method).return_value = 0
    def read(node, out):
        out.nCurValue = out.fCurValue = nodes[node]
        return 0
    def write(node, value):
        nodes[node] = value
        return 0
    for method in ('MV_CC_GetIntValueEx', 'MV_CC_GetFloatValue', 'MV_CC_GetEnumValue'):
        getattr(camera, method).side_effect = read
    camera.MV_CC_SetEnumValue.side_effect = write
    camera.MV_CC_SetFloatValue.side_effect = write
    camera.MV_CC_SetBoolValue.side_effect = write
    def read_bool(node, out):
        out.value = nodes[node]
        return 0
    camera.MV_CC_GetBoolValue.side_effect = read_bool
    def enum(layers, out):
        out.nDeviceNum = 1
        out.pDeviceInfo = [ct.pointer(info)]
        return 0
    factory = Mock(return_value=camera)
    factory.MV_CC_Initialize.return_value = factory.MV_CC_Finalize.return_value = 0
    factory.MV_CC_EnumDevices.side_effect = enum
    sdk = NS(MvCamera=factory, MV_CC_DEVICE_INFO_LIST=NS, MV_CC_DEVICE_INFO=Info,
             MV_USB_DEVICE=1, MV_GIGE_DEVICE=2, MV_ACCESS_Exclusive=1,
             MVCC_INTVALUE_EX=NS, MVCC_ENUMVALUE=NS, MVCC_FLOATVALUE=NS,
             MV_FRAME_OUT=NS, PixelType_Gvsp_Mono8=1)
    buffer = (ct.c_ubyte * 4)(1, 2, 3, 4)
    def frame(out, timeout):
        out.pBufAddr = ct.cast(buffer, ct.POINTER(ct.c_ubyte))
        out.stFrameInfo = NS(nWidth=2, nHeight=2, nFrameLen=4, enPixelType=1,
                            nFrameNum=1, nDevTimeStampHigh=0, nDevTimeStampLow=5)
        return 0
    camera.MV_CC_GetImageBuffer.side_effect = frame
    return sdk, camera, nodes, buffer


class HikTests(unittest.TestCase):
    def test_factory_is_lazy_and_missing_intrinsics_blocks_normal_capture(self):
        with patch('handeye.camera.hik.load_sdk') as loader:
            camera = create_camera(dict(driver='hik', exposure_us=20000, gain_db=0))
            with self.assertRaisesRegex(ValueError, 'intrinsics_path'):
                camera.connect()
            loader.assert_not_called()

    def test_controls_frame_copy_and_release(self):
        sdk, handle, nodes, buffer = fake_sdk()
        with patch('handeye.camera.hik.load_sdk', return_value=sdk):
            camera = HikCamera()
            camera.connect(require_intrinsics=False)
            self.assertEqual([nodes[n] for n in ('ExposureAuto','ExposureTime','GainAuto','Gain')], [0,20000,0,0])
            image, depth = camera.get_data()
            buffer[0] = 99
            self.assertEqual(int(image[0,0]),1)
            self.assertIsNone(depth)
            handle.MV_CC_FreeImageBuffer.assert_called_once()
            with self.assertRaisesRegex(ValueError, 'without calibrated'):
                camera.connect()
            camera.disconnect()
            camera.disconnect()
            handle.MV_CC_CloseDevice.assert_called_once()
            sdk.MvCamera.MV_CC_Finalize.assert_called_once()

    def test_partial_open_failure_cleans_up(self):
        sdk, handle, _, _ = fake_sdk()
        handle.MV_CC_StartGrabbing.return_value = 1
        with patch('handeye.camera.hik.load_sdk', return_value=sdk):
            camera = HikCamera()
            with self.assertRaisesRegex(RuntimeError, 'start grabbing'):
                camera.connect(require_intrinsics=False)
            handle.MV_CC_CloseDevice.assert_called_once()
            handle.MV_CC_DestroyHandle.assert_called_once()
            sdk.MvCamera.MV_CC_Finalize.assert_called_once()
            self.assertFalse(camera.connected)

    def test_malformed_frame_still_releases_sdk_buffer(self):
        sdk, handle, _, _ = fake_sdk()
        with patch('handeye.camera.hik.load_sdk', return_value=sdk):
            camera = HikCamera()
            camera.connect(require_intrinsics=False)
            camera.im_width = 3
            with self.assertRaisesRegex(RuntimeError, 'resolution changed'):
                camera.get_data()
            handle.MV_CC_FreeImageBuffer.assert_called_once()
            camera.disconnect()

    def test_calibration_serial_and_resolution_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'intrinsics.json'
            for serial, size, error in [('OTHER',[2,2],'serial'), ('TEST',[3,2],'resolution'), ('TEST',[2,2],None)]:
                path.write_text(json.dumps(dict(camera=dict(serial=serial), image_size=size,
                    K=[[10,0,1],[0,10,1],[0,0,1]], D=[0,0,0,0,0])))
                sdk, handle, _, _ = fake_sdk()
                with patch('handeye.camera.hik.load_sdk', return_value=sdk):
                    camera = HikCamera(intrinsics_path=str(path))
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            camera.connect()
                        handle.MV_CC_StartGrabbing.assert_not_called()
                    else:
                        camera.connect()
                        self.assertEqual(camera.intrinsics.shape, (3,3))
                        camera.disconnect()

    def test_factory_applies_requested_frame_rate_and_records_readback(self):
        sdk, handle, nodes, _ = fake_sdk()
        with patch('handeye.camera.hik.load_sdk', return_value=sdk):
            camera = create_camera(dict(driver='hik', fps=20, exposure_us=20000, gain_db=0))
            camera.connect(require_intrinsics=False)
            self.assertTrue(nodes['AcquisitionFrameRateEnable'])
            self.assertEqual(nodes['AcquisitionFrameRate'], 20)
            self.assertEqual(camera.settings['AcquisitionFrameRate'], 20)
            camera.get_data()
            self.assertEqual(camera.last_frame_metadata['configured_frame_rate_hz'], 20)
            camera.disconnect()

    def test_frame_rate_clamping_is_rejected_before_grabbing(self):
        sdk, handle, nodes, _ = fake_sdk()
        write = handle.MV_CC_SetFloatValue.side_effect
        def clamp(node, value):
            return write(node, 15 if node == 'AcquisitionFrameRate' else value)
        handle.MV_CC_SetFloatValue.side_effect = clamp
        with patch('handeye.camera.hik.load_sdk', return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, 'AcquisitionFrameRate readback mismatch'):
                HikCamera(fps=20).connect(require_intrinsics=False)
            handle.MV_CC_StartGrabbing.assert_not_called()
            handle.MV_CC_CloseDevice.assert_called_once()
            sdk.MvCamera.MV_CC_Finalize.assert_called_once()

    def test_frame_rate_enable_failure_is_rejected_before_grabbing(self):
        sdk, handle, nodes, _ = fake_sdk()
        handle.MV_CC_GetBoolValue.side_effect = lambda node, out: 0
        with patch('handeye.camera.hik.load_sdk', return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, 'did not switch on'):
                HikCamera(fps=20).connect(require_intrinsics=False)
            handle.MV_CC_StartGrabbing.assert_not_called()
            handle.MV_CC_CloseDevice.assert_called_once()

    def test_invalid_settings(self):
        for kwargs in [dict(exposure_us=0),dict(gain_db=float('nan')),dict(gain_auto='continuous'),
                       dict(fps=0),dict(fps=float('nan')),dict(fps=True),dict(fps='20')]:
            with self.assertRaises(ValueError):
                HikCamera(**kwargs)
