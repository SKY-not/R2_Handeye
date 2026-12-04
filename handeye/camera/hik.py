"""Hikrobot MVS adapter; SDK imports are deferred until connection."""
import ctypes as ct
import importlib
import math
import os
from pathlib import Path
import platform
import sys
import warnings

import numpy as np

from handeye.config import load_config
from handeye.camera.model import validate_camera_matrix, opencv_distortion


_dll_directories = []


def load_sdk():
    bits = '64' if ct.sizeof(ct.c_void_p) == 8 else '32'
    roots = [os.environ.get('MVS_SDK_PATH')]
    if sys.platform == 'win32':
        roots += [r'C:\Program Files (x86)\MVS\Development',
                  r'C:\Program Files\MVS\Development']
    elif sys.platform.startswith('linux'):
        roots += ['/opt/MVS']
    else:
        raise RuntimeError('MVS capture supports Windows and Linux')
    candidates = [p for root in roots if root for p in
                  (Path(root), Path(root)/'Samples/Python/MvImport',
                   Path(root)/f'Samples/{bits}/Python/MvImport')]
    binding = next((p for p in candidates if (p/'MvCameraControl_class.py').is_file()), None)
    if binding is None:
        raise RuntimeError('MVS bindings not found; set MVS_SDK_PATH to the SDK root or MvImport directory')
    if sys.platform == 'win32':
        arch = 'Win64_x64' if bits == '64' else 'Win32_i86'
        folders = [os.environ.get('MVS_DLL_PATH')]
        folders += [str(Path(p)/arch) for p in
                    (r'C:\Program Files (x86)\Common Files\MVS\Runtime',
                     r'C:\Program Files\Common Files\MVS\Runtime')]
        for folder in folders:
            if folder and (Path(folder)/'MvCameraControl.dll').is_file():
                _dll_directories.append(os.add_dll_directory(folder))
                if folder not in os.environ.get('PATH', '').split(os.pathsep):
                    os.environ['PATH'] = folder + os.pathsep + os.environ.get('PATH', '')
                break
    elif not os.environ.get('MVCAM_COMMON_RUNENV'):
        machine = platform.machine()
        arch = {'aarch64': 'aarch64', 'armv7l': 'armhf', 'armv6l': 'armhf'}.get(machine, bits)
        runtime = next((p/'lib' for p in (binding, *binding.parents)
                        if (p/'lib'/arch/'libMvCameraControl.so').is_file()), None)
        if runtime is None:
            raise RuntimeError('Set MVCAM_COMMON_RUNENV to the MVS lib directory')
        os.environ['MVCAM_COMMON_RUNENV'] = str(runtime)
    if str(binding) not in sys.path:
        sys.path.insert(0, str(binding))
    try:
        return importlib.import_module('MvCameraControl_class')
    except (ImportError, OSError) as error:
        raise RuntimeError(f'Cannot load MVS SDK; check runtime path and architecture: {error}') from error


def check(code, operation):
    if code:
        raise RuntimeError(f'MVS {operation} failed: 0x{code & 0xffffffff:08x}')


class HikCamera:
    """Raw Mono8/BGR8 images with calibrated OpenCV intrinsics; no depth."""

    def __init__(self, device_id=None, exposure_us=20000, gain_db=0,
                 exposure_auto='off', gain_auto='off', intrinsics_path=None, fps=None):
        if exposure_auto != 'off' or gain_auto != 'off':
            raise ValueError('HIK capture currently requires exposure_auto and gain_auto off')
        if not math.isfinite(exposure_us) or exposure_us <= 0:
            raise ValueError('exposure_us must be finite and positive')
        if not math.isfinite(gain_db) or gain_db < 0:
            raise ValueError('gain_db must be finite and nonnegative')
        if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float))
                                or not math.isfinite(fps) or fps <= 0):
            raise ValueError('fps must be finite and positive')
        self.fps = None if fps is None else float(fps)
        self.device_id = device_id
        self.exposure_us, self.gain_db = float(exposure_us), float(gain_db)
        self.intrinsics_path = intrinsics_path
        self.intrinsics = self.dist_coeffs = self.source_camera_model = None
        self.distortion_model = 'opencv'
        self.im_width = self.im_height = 0
        self.enable_depth = False
        self.connected = self._initialized = self._created = self._opened = self._grabbing = False
        self.sdk = self.cam = None
        self.last_frame_metadata = {}
        self.settings = {}

    def _read(self, node, kind):
        struct, method, field = {
            'int': ('MVCC_INTVALUE_EX', 'MV_CC_GetIntValueEx', 'nCurValue'),
            'enum': ('MVCC_ENUMVALUE', 'MV_CC_GetEnumValue', 'nCurValue'),
            'float': ('MVCC_FLOATVALUE', 'MV_CC_GetFloatValue', 'fCurValue'),
        }[kind]
        value = getattr(self.sdk, struct)()
        check(getattr(self.cam, method)(node, value), f'read {node}')
        return getattr(value, field)

    def _load_intrinsics(self, required):
        self.intrinsics = self.dist_coeffs = self.source_camera_model = None
        if not self.intrinsics_path:
            if required:
                raise ValueError('HIK intrinsics_path is empty; calibrate this camera before hand-eye capture')
            return None
        data = load_config(self.intrinsics_path)
        K = validate_camera_matrix(data['K'])
        D = np.asarray(data['D'], dtype=np.float64).reshape(-1)
        if D.size not in (4, 5, 8, 12, 14):
            raise ValueError('Invalid OpenCV distortion coefficient count')
        D = opencv_distortion(data.get('distortion_model', 'opencv'), D)
        size = data['image_size']
        if len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
            raise ValueError('Invalid calibration image_size')
        serial = data.get('camera', {}).get('serial')
        if not serial:
            raise ValueError('Calibration must identify camera.serial')
        self.intrinsics, self.dist_coeffs = K.copy(), D.reshape(-1, 1)
        self.source_camera_model = {'camera_matrix': K.copy(), 'dist_coeffs': D.copy(),
                                    'distortion_model': 'opencv', 'image_size': list(size)}
        return serial, tuple(size)

    def connect(self, *, require_intrinsics=True):
        if self.connected:
            if require_intrinsics and self.intrinsics is None:
                raise ValueError('HIK camera is connected without calibrated intrinsics')
            return
        calibration = self._load_intrinsics(require_intrinsics)
        self.sdk = load_sdk()
        try:
            check(self.sdk.MvCamera.MV_CC_Initialize(), 'initialize')
            self._initialized = True
            devices = self.sdk.MV_CC_DEVICE_INFO_LIST()
            check(self.sdk.MvCamera.MV_CC_EnumDevices(
                self.sdk.MV_USB_DEVICE | self.sdk.MV_GIGE_DEVICE, devices), 'enumerate')
            matches = []
            for i in range(devices.nDeviceNum):
                info = ct.cast(devices.pDeviceInfo[i], ct.POINTER(self.sdk.MV_CC_DEVICE_INFO)).contents
                info = self.sdk.MV_CC_DEVICE_INFO.from_buffer_copy(info)
                if info.nTLayerType == self.sdk.MV_USB_DEVICE:
                    details = info.SpecialInfo.stUsb3VInfo
                elif info.nTLayerType == self.sdk.MV_GIGE_DEVICE:
                    details = info.SpecialInfo.stGigEInfo
                else:
                    continue
                serial = bytes(details.chSerialNumber).split(b'\0', 1)[0].decode('ascii')
                if self.device_id is None or self.device_id == serial:
                    matches.append((serial, info))
            if len(matches) != 1:
                raise ValueError(f'Expected one selected HIK camera, found {len(matches)}; set device_id')
            serial, info = matches[0]
            if calibration and serial != calibration[0]:
                raise ValueError('Calibration serial does not match connected camera')
            self.device_id = serial
            self.cam = self.sdk.MvCamera()
            check(self.cam.MV_CC_CreateHandle(info), 'create handle')
            self._created = True
            check(self.cam.MV_CC_OpenDevice(self.sdk.MV_ACCESS_Exclusive, 0), 'open device')
            self._opened = True
            self.im_width, self.im_height = (self._read(n, 'int') for n in ('Width', 'Height'))
            if calibration:
                if (self.im_width, self.im_height) != calibration[1]:
                    raise ValueError('Camera resolution does not match calibration image_size')
                if any(self._read(n, 'int') != 0 for n in ('OffsetX', 'OffsetY')):
                    raise ValueError('HIK calibration requires zero ROI offsets')
            if info.nTLayerType == self.sdk.MV_GIGE_DEVICE:
                packet = int(self.cam.MV_CC_GetOptimalPacketSize())
                packet = packet if 0 < packet <= 65535 else 1500
                code = self.cam.MV_CC_SetIntValueEx('GevSCPSPacketSize', packet)
                if code and packet != 1500:
                    code = self.cam.MV_CC_SetIntValueEx('GevSCPSPacketSize', 1500)
                check(code, 'set GigE packet size')
            for node in ('TriggerMode', 'ExposureAuto', 'GainAuto'):
                check(self.cam.MV_CC_SetEnumValue(node, 0), f'disable {node}')
                if self._read(node, 'enum') != 0:
                    raise RuntimeError(f'{node} did not switch off')
            for node, value in (('ExposureTime', self.exposure_us), ('Gain', self.gain_db)):
                check(self.cam.MV_CC_SetFloatValue(node, value), f'set {node}')
                actual = self._read(node, 'float')
                if not math.isclose(actual, value, rel_tol=1e-4, abs_tol=1e-3):
                    raise RuntimeError(f'{node} readback mismatch: requested {value}, got {actual}')
                self.settings[node] = actual
            if self.fps is not None:
                check(self.cam.MV_CC_SetBoolValue('AcquisitionFrameRateEnable', True),
                      'enable acquisition frame rate')
                enabled = ct.c_bool()
                check(self.cam.MV_CC_GetBoolValue('AcquisitionFrameRateEnable', enabled),
                      'read acquisition frame rate enable')
                if not enabled.value:
                    raise RuntimeError('AcquisitionFrameRateEnable did not switch on')
                check(self.cam.MV_CC_SetFloatValue('AcquisitionFrameRate', self.fps),
                      'set acquisition frame rate')
                actual = self._read('AcquisitionFrameRate', 'float')
                if not math.isclose(actual, self.fps, rel_tol=1e-4, abs_tol=1e-3):
                    raise RuntimeError(f'AcquisitionFrameRate readback mismatch: requested {self.fps}, got {actual}')
                self.settings.update(AcquisitionFrameRateEnable=True, AcquisitionFrameRate=actual)
            self.settings.update(ExposureAuto=0, GainAuto=0, Width=self.im_width, Height=self.im_height)
            check(self.cam.MV_CC_StartGrabbing(), 'start grabbing')
            self._grabbing = self.connected = True
        except BaseException:
            self.disconnect()
            raise

    def get_data(self):
        if not self.connected:
            self.connect()
        frame = self.sdk.MV_FRAME_OUT()
        timeout_ms = max(1000, math.ceil(self.exposure_us / 1000) + 500)
        check(self.cam.MV_CC_GetImageBuffer(frame, timeout_ms), 'get frame')
        try:
            info = frame.stFrameInfo
            width, height = int(info.nWidth), int(info.nHeight)
            if (width, height) != (self.im_width, self.im_height) or not frame.pBufAddr:
                raise RuntimeError('Empty frame or camera resolution changed')
            if info.enPixelType == self.sdk.PixelType_Gvsp_Mono8:
                if info.nFrameLen < width * height:
                    raise RuntimeError('Incomplete Mono8 frame')
                image = np.ctypeslib.as_array(frame.pBufAddr, shape=(width*height,)).reshape(height, width).copy()
            else:
                length = width * height * 3
                buffer = (ct.c_ubyte * length)()
                params = self.sdk.MV_CC_PIXEL_CONVERT_PARAM_EX()
                params.nWidth, params.nHeight = width, height
                params.pSrcData, params.nSrcDataLen = frame.pBufAddr, info.nFrameLen
                params.enSrcPixelType = info.enPixelType
                params.enDstPixelType = self.sdk.PixelType_Gvsp_BGR8_Packed
                params.pDstBuffer, params.nDstBufferSize = buffer, length
                check(self.cam.MV_CC_ConvertPixelTypeEx(params), 'convert to BGR8')
                if params.nDstLen != length:
                    raise RuntimeError('Incomplete converted frame')
                image = np.ctypeslib.as_array(buffer).reshape(height, width, 3).copy()
            self.last_frame_metadata = {
                'frame_number': int(info.nFrameNum),
                'device_timestamp_ticks': (int(info.nDevTimeStampHigh) << 32) | int(info.nDevTimeStampLow),
                'exposure_us': self.settings['ExposureTime'], 'gain_db': self.settings['Gain'],
                'exposure_auto': 'off', 'gain_auto': 'off', 'controls_source': 'connection_readback',
                'configured_frame_rate_hz': self.settings.get('AcquisitionFrameRate'),
            }
            return image, None
        finally:
            check(self.cam.MV_CC_FreeImageBuffer(frame), 'free image buffer')

    def get_color_image(self):
        return self.get_data()[0]

    def is_connected(self):
        return self.connected

    def disconnect(self):
        errors = []
        for flag, method in (('_grabbing', 'MV_CC_StopGrabbing'),
                             ('_opened', 'MV_CC_CloseDevice'), ('_created', 'MV_CC_DestroyHandle')):
            if getattr(self, flag):
                try:
                    check(getattr(self.cam, method)(), method)
                except Exception as error:
                    errors.append(str(error))
                setattr(self, flag, False)
        if self._initialized:
            try:
                check(self.sdk.MvCamera.MV_CC_Finalize(), 'finalize')
            except Exception as error:
                errors.append(str(error))
            self._initialized = False
        self.connected = False
        if errors:
            warnings.warn('MVS cleanup: ' + '; '.join(errors))
