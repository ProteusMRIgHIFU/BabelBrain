'''
Master domain support for Step 1.

Step 1 converts the medical images (SimNIBS labels, CT/ZTE/PETRA/density maps) into
a voxel domain the BabelViscoFDTD solver understands, aligned to the acoustic beam.
Most of that work does not depend on the trajectory. Here it is done once, on a
"master domain": a grid in the T1W orientation at the simulation step
(set by the frequency and PPW). Every trajectory then extracts its beam-aligned
grid from the master with a single lookup per voxel.

This module holds the parts that do not need the GPU callbacks of
BabelDatasetPreps:

* naming of the MasterDomain_<Frequency>_<PPW>_<CTInput> folders,
* SHA256 manifests that decide whether a master (or an expensive intermediate
  stage, such as meshes or CT coregistration) can be reused,
* the per-trajectory record that tells whether an existing Step 1 output still
  matches the current trajectory,
* the geometry of the trajectory-aligned grid and the numba lookup kernels.

Imports are kept light (numba is imported only when a kernel is first used) so
the GUI process can use the record helpers without paying for numba at startup.
'''
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np

# Bump when the content or layout of the master files changes: older masters are then rebuilt
MASTER_FORMAT_VERSION = 2
MANIFEST_NAME = 'manifest.json'
# master arrays, saved together with BabelViscoFDTD.H5pySimple (Blosc compressed)
MASTER_DATA_NAME = 'master.h5'
LABELS_KEY = 'labels'
HU_COEF_KEY = 'hu_coef'
HULL_KEY = 'head_hull'
# files of older master formats, removed when the master is rebuilt
OBSOLETE_FILES = ('labels.npy', 'hu_coef.npy', 'head_hull.npy')
QA_LABELS_NAME = 'MasterLabels.nii.gz'
TRAJECTORY_RECORD_SUFFIX = 'Step1Trajectory.json'

# Voxels added around the head on each side of the master grid, and around the bone for the
# B-spline coefficients of the CT values (the recursive prefilter needs the extra room to be exact
# at the bone: its boundary effect decays as 0.268**distance)
MASTER_PAD = 4
HU_COEF_PAD = 12
# Coefficients farther than this (voxels, per axis) from any bone voxel of the master are set to 0
# before saving, so they compress. Trajectory extractions evaluate the spline only at voxels whose
# nearest master voxel n is bone; the cubic support of a point p with round(p) = n spans
# floor(p)-1 .. floor(p)+2, inside n-2 .. n+2. One voxel more for safety.
HU_COEF_SUPPORT = 3

# Packing of the master label volume (uint8)
#   bits 0-2: tissue  0 = water/background, 1 = skin/soft tissue, 2 = bone, 4 = brain
#   bits 3-4: soft tissue segmentation of the brain, 0 = none, 1 = white matter, 2 = gray matter, 3 = CSF
#   bit  5  : air region (sinuses, ...) from the CT
TISSUE_MASK = 0b111
SOFT_SHIFT = 3
SOFT_MASK = 0b11
AIR_SHIFT = 5

# Keyword arguments of GetSkullMaskFromSimbNIBSSTL that do not change the master domain: they are
# only used per trajectory, are paths whose content is hashed instead, or have no effect on results.
# Every other keyword goes into the master manifest, so a parameter added later forces a rebuild by
# default instead of silently reusing a master computed without it.
NON_MASTER_KEYS = {
    # trajectory and per-trajectory processing
    'Mat4Trajectory', 'TrajectoryType', 'TrajectoryNumber', 'Location', 'Foc', 'TxDiam',
    'factorEnlargeRadius', 'TrabecularProportion', 'bApplyBOXFOV', 'FOVDiameter', 'FOVLength',
    'CT_quantification', 'bFlipINifti', 'bFlipJNifti', 'prefix',
    # inputs given by path: their content is hashed (see MasterInputFiles)
    'SimbNIBSDir', 'T1Source_nii', 'T1Conformal_nii', 'CT_or_ZTE_input',
    # control flags and settings without effect on the results
    'bPlot', 'bForceFullRecalculation', 'bForceUseBlender', 'DeviceName', 'bMaximizeBoneRim',
    'bSaveCTMaximized', 'SimbNINBSRoot', 'Frequency', 'BasePPW', 'bUseMasterDomain',
}

CT_INPUT_LABELS = {1: 'CT', 2: 'ZTE', 3: 'PETRA', 4: 'Density'}


def IsMasterDomainEnabled(bUseMasterDomain=None):
    '''
    Whether Step 1 uses the master domain. An explicit argument wins; otherwise the master domain
    is used unless the environment variable BABELBRAIN_LEGACY_STEP1 is set to a value other than 0
    (the legacy path recomputes everything per trajectory, as BabelBrain did before, and is what
    the bit-exact regression references were generated with).
    '''
    if bUseMasterDomain is not None:
        return bool(bUseMasterDomain)
    return os.environ.get('BABELBRAIN_LEGACY_STEP1', '0') in ('', '0')


def CTInputLabel(CTType, CT_or_ZTE_input):
    '''Name of the skull imaging input: CT, ZTE, PETRA, Density or NONE (T1W only).'''
    if CT_or_ZTE_input is None or CTType in (0, None):
        return 'NONE'
    if CTType not in CT_INPUT_LABELS:
        raise ValueError('Unknown CT type %s' % str(CTType))
    return CT_INPUT_LABELS[CTType]


def MasterDomainDirName(CTLabel, SpatialStep, Frequency=None, BasePPW=None):
    '''
    Folder name of a master domain, e.g. MasterDomain_500kHz_6PPW_CT. Frequency and PPW follow the
    same formatting as the BabelBrain output prefixes. Callers that only know the spatial step
    (scripts) get MasterDomain_0p368mm_CT instead.
    '''
    if Frequency is not None and BasePPW is not None:
        return 'MasterDomain_%ikHz_%iPPW_%s' % (int(Frequency / 1e3), int(BasePPW), CTLabel)
    return 'MasterDomain_%smm_%s' % (('%.3f' % SpatialStep).replace('.', 'p'), CTLabel)


# ---------------------------------------------------------------------------------------------
# Hashing and JSON records
# ---------------------------------------------------------------------------------------------
_HASH_MEMO = {}


def Sha256File(filename, chunk_size=4 << 20):
    '''SHA256 of a file's content. Memoized per process on (path, size, modification time).'''
    filename = os.path.abspath(filename)
    st = os.stat(filename)
    key = (filename, st.st_size, st.st_mtime_ns)
    if key in _HASH_MEMO:
        return _HASH_MEMO[key]
    h = hashlib.sha256()
    with open(filename, 'rb') as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            h.update(data)
    digest = h.hexdigest()
    _HASH_MEMO[key] = digest
    return digest


def _jsonable(v):
    '''Convert values (numpy scalars and arrays, tuples, paths) to plain JSON types.'''
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v)
    if v is None or isinstance(v, (int, str)):
        return v
    return str(v)


def CanonicalJson(v):
    return json.dumps(_jsonable(v), sort_keys=True, separators=(',', ':'))


def RecordId(v):
    '''Short identifier (SHA256 of the canonical JSON) of a record.'''
    return hashlib.sha256(CanonicalJson(v).encode('utf-8')).hexdigest()


def InputsRecord(files):
    '''{name: {'path', 'sha256', 'size'}} for the given {name: path}; None paths are skipped.'''
    rec = {}
    for name, path in files.items():
        if path is None:
            continue
        if not os.path.isfile(path):
            raise FileNotFoundError('Input file for %s not found: %s' % (name, path))
        rec[name] = {'path': os.path.abspath(path), 'sha256': Sha256File(path),
                     'size': os.path.getsize(path)}
    return rec


def CompareInputs(expected, current):
    '''Reasons (list of str) why two InputsRecord differ, empty if they match by content.'''
    reasons = []
    for name in sorted(set(expected) | set(current)):
        if name not in expected:
            reasons.append('new input %s' % name)
        elif name not in current:
            reasons.append('input %s no longer used' % name)
        elif expected[name]['sha256'] != current[name]['sha256']:
            reasons.append('content of input %s changed (%s)' % (name, current[name]['path']))
    return reasons


def CompareParams(expected, current):
    reasons = []
    expected = _jsonable(expected)
    current = _jsonable(current)
    for k in sorted(set(expected) | set(current)):
        if k not in expected:
            reasons.append('new parameter %s' % k)
        elif k not in current:
            reasons.append('parameter %s no longer used' % k)
        elif CanonicalJson(expected[k]) != CanonicalJson(current[k]):
            reasons.append('parameter %s changed (%s -> %s)' % (k, expected[k], current[k]))
    return reasons


def ReadJson(filename):
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _DefaultFileMode(tmp):
    '''mkstemp creates files readable by the owner only: give them the usual umask permissions.'''
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)


def WriteJsonAtomic(filename, data):
    '''Write JSON through a temporary file and a rename, so readers never see a partial file.'''
    d = os.path.dirname(os.path.abspath(filename))
    fd, tmp = tempfile.mkstemp(prefix='.tmp_', suffix='.json', dir=d)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(_jsonable(data), f, indent=1, sort_keys=True)
        _DefaultFileMode(tmp)
        os.replace(tmp, filename)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def SaveMasterData(master_dir, data):
    '''Save the master arrays (dict) in MASTER_DATA_NAME through a temporary file and a rename.
    Returns the file name, relative to master_dir.'''
    from BabelViscoFDTD.H5pySimple import SaveToH5py
    fd, tmp = tempfile.mkstemp(prefix='.tmp_', suffix='.h5', dir=master_dir)
    os.close(fd)
    try:
        SaveToH5py(data, tmp)
        _DefaultFileMode(tmp)
        os.replace(tmp, os.path.join(master_dir, MASTER_DATA_NAME))
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return MASTER_DATA_NAME


def LoadMasterArray(master_dir, key):
    '''One array of the master data. Only that array is read, so the caller can free each one
    before loading the next.'''
    from BabelViscoFDTD.H5pySimple import ReadFromH5pyStream, CloseAllH5Streams
    fn = os.path.join(master_dir, MASTER_DATA_NAME)
    try:
        return ReadFromH5pyStream(fn).pop(key)
    finally:
        CloseAllH5Streams(fname=fn)


# ---------------------------------------------------------------------------------------------
# Stage cache: reuse of an expensive intermediate result (meshes, CT coregistration)
# ---------------------------------------------------------------------------------------------
class StageCache(object):
    '''
    JSON record of an intermediate stage: the SHA256 of its inputs, its parameters and the SHA256
    of the files it produced. The stage can be skipped when all three still match, which is
    decided by content, not by file names.
    '''

    def __init__(self, filename, stage):
        self.filename = filename
        self.stage = stage

    def check(self, inputs, params, outputs):
        prev = ReadJson(self.filename)
        if prev is None or prev.get('stage') != self.stage or \
           prev.get('format_version') != MASTER_FORMAT_VERSION:
            return False, ['no previous record']
        reasons = CompareInputs(prev.get('inputs', {}), InputsRecord(inputs))
        reasons += CompareParams(prev.get('params', {}), params)
        prev_out = prev.get('outputs', {})
        for name, path in outputs.items():
            if not os.path.isfile(path):
                reasons.append('output %s missing' % path)
            elif name not in prev_out or Sha256File(path) != prev_out[name]['sha256']:
                reasons.append('output %s changed since it was produced' % path)
        return len(reasons) == 0, reasons

    def record(self, inputs, params, outputs):
        WriteJsonAtomic(self.filename, {'stage': self.stage,
                                        'format_version': MASTER_FORMAT_VERSION,
                                        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
                                        'inputs': InputsRecord(inputs),
                                        'params': params,
                                        'outputs': InputsRecord(outputs)})

    def invalidate(self):
        if os.path.isfile(self.filename):
            os.remove(self.filename)


# ---------------------------------------------------------------------------------------------
# Master manifest
# ---------------------------------------------------------------------------------------------
def MasterParams(kargs, SpatialStep, T1Conformal, SimbNIBSType):
    '''Parameters a master domain depends on (everything except NON_MASTER_KEYS).'''
    params = {k: v for k, v in kargs.items() if k not in NON_MASTER_KEYS}
    params['SpatialStep'] = float(SpatialStep)
    params['SimbNIBSType'] = SimbNIBSType
    # the master grid follows the T1W orientation: changes in its geometry need a new master
    params['T1Conformal_affine'] = np.round(T1Conformal.affine, 6)
    params['T1Conformal_shape'] = list(T1Conformal.shape[:3])
    params['BABELBRAIN_TSUS_EXVIVO'] = os.environ.get('BABELBRAIN_TSUS_EXVIVO', '0')
    return _jsonable(params)


def MasterRequest(input_files, params):
    return {'format_version': MASTER_FORMAT_VERSION,
            'inputs': InputsRecord(input_files),
            'params': _jsonable(params)}


def CheckMaster(master_dir, request):
    '''
    (valid, reasons, manifest). A master is valid when its manifest was written (it is written
    last, so an interrupted build is never valid), the format version, the SHA256 of every input
    and every parameter match, and the data files are present with their recorded sizes.
    '''
    manifest = ReadJson(os.path.join(master_dir, MANIFEST_NAME))
    if manifest is None:
        return False, ['no master domain at %s' % master_dir], None
    if manifest.get('format_version') != MASTER_FORMAT_VERSION:
        return False, ['master format %s, current %s' % (manifest.get('format_version'),
                                                          MASTER_FORMAT_VERSION)], manifest
    reasons = CompareInputs(manifest.get('inputs', {}), request['inputs'])
    reasons += CompareParams(manifest.get('params', {}), request['params'])
    for name, size in manifest.get('files', {}).items():
        fn = os.path.join(master_dir, name)
        if not os.path.isfile(fn):
            reasons.append('master file %s missing' % name)
        elif os.path.getsize(fn) != size:
            reasons.append('master file %s changed' % name)
    return len(reasons) == 0, reasons, manifest


def InvalidateMaster(master_dir):
    '''Remove the manifest (first step of a rebuild) and the data files of older master formats.'''
    for name in (MANIFEST_NAME,) + OBSOLETE_FILES:
        fn = os.path.join(master_dir, name)
        if os.path.isfile(fn):
            os.remove(fn)


def WriteMasterManifest(master_dir, request, geometry, file_names):
    manifest = dict(request)
    manifest['geometry'] = _jsonable(geometry)
    manifest['files'] = {n: os.path.getsize(os.path.join(master_dir, n)) for n in file_names}
    manifest['created'] = time.strftime('%Y-%m-%d %H:%M:%S')
    manifest['master_id'] = RecordId({k: manifest[k] for k in ('inputs', 'params', 'geometry')})
    WriteJsonAtomic(os.path.join(master_dir, MANIFEST_NAME), manifest)
    return manifest


# ---------------------------------------------------------------------------------------------
# Per-trajectory record (written next to <prefix>BabelViscoInput.nii.gz)
# ---------------------------------------------------------------------------------------------
def TrajectoryRecordName(mask_fname):
    '''<prefix>Step1Trajectory.json for <prefix>BabelViscoInput.nii.gz.'''
    return mask_fname.split('BabelViscoInput.nii.gz')[0] + TRAJECTORY_RECORD_SUFFIX


def SelectTrajectory(Mat4Trajectory, TrajectoryNumber=0):
    RMat = np.array(Mat4Trajectory, dtype=np.float64)
    if RMat.ndim == 3:
        RMat = RMat[:, :, TrajectoryNumber]
    return RMat


def TrajectoryMatchesRecord(mask_fname, RMat, atol=1e-6):
    '''
    True/False whether the trajectory used for an existing Step 1 output equals RMat, None when
    the output has no record (it was produced by an older release or the legacy path). A trajectory
    re-exported under the same ID but with a different matrix gives False.
    '''
    rec = ReadJson(TrajectoryRecordName(mask_fname))
    if rec is None or 'trajectory' not in rec:
        return None
    prev = np.array(rec['trajectory'], dtype=np.float64)
    return prev.shape == RMat.shape and bool(np.allclose(prev, RMat, atol=atol, rtol=0))


# ---------------------------------------------------------------------------------------------
# Geometry of the trajectory-aligned grid
# ---------------------------------------------------------------------------------------------
def TrajectoryGrid(hull_points, RMat3, SpatialStep, Location, box=None):
    '''
    Affine and shape of the beam-aligned grid, built as the legacy Step 1 did: axes along the
    trajectory rotation, voxels of SpatialStep on a lattice anchored at the world origin, covering
    the head (here from the convex hull of the skin surface). With box=(FOVDiameter, FOVLength) the
    grid is limited to the FOV box centered on the target, which is aligned with the grid axes.
    Returns (affine, shape, LocFocalPoint).
    '''
    RMat4 = np.eye(4)
    RMat4[:3, :3] = np.asarray(RMat3, np.float64) * SpatialStep
    InvRMat4 = np.linalg.inv(RMat4)
    pts = np.hstack((hull_points, np.ones((hull_points.shape[0], 1)))).T
    IJK = np.round(InvRMat4 @ pts).astype(np.int64)[:3]
    lo = IJK.min(axis=1)
    hi = IJK.max(axis=1)
    if box is not None:
        FOVDiameter, FOVLength = box
        c = (InvRMat4 @ np.array([Location[0], Location[1], Location[2], 1.0]))[:3]
        half = np.array([FOVDiameter / 2, FOVDiameter / 2, FOVLength / 2]) / SpatialStep
        lo = np.maximum(lo, np.ceil(c - half).astype(np.int64))
        hi = np.minimum(hi, np.floor(c + half).astype(np.int64))
        if np.any(hi < lo):
            raise ValueError('The FOV box does not intersect the head')
    affine = RMat4.copy()
    affine[:3, 3] = (RMat4 @ np.array([lo[0], lo[1], lo[2], 1.0]))[:3]
    shape = tuple(int(x) for x in (hi - lo + 1))
    LocFocalPoint = np.round(np.linalg.inv(affine) @ np.array([Location[0], Location[1],
                                                               Location[2], 1.0])).astype(np.int64)[:3]
    return affine, shape, LocFocalPoint


# ---------------------------------------------------------------------------------------------
# Lookup kernels (numba, compiled on first use)
# ---------------------------------------------------------------------------------------------
_KERNELS = {}


def _CacheKernels():
    '''
    Use numba's on-disk cache only where it is safe: not in a frozen app (no writable source
    folder), and only when this module is imported as MasterDomain, as BabelBrain and its Step 1
    worker do. A cache entry records the name of the module that wrote it, and every import name
    shares the same cache folder: an entry written under BabelBrain.MasterDomain (tests, scripts)
    cannot be loaded by the app, and the reverse.
    '''
    return __name__ == 'MasterDomain' and not getattr(sys, 'frozen', False)


def _kernels(cache=None):
    if cache is None:
        cache = _CacheKernels()
    if cache in _KERNELS:
        return _KERNELS[cache]
    import numba as nb
    jit = nb.njit(parallel=True, cache=cache)

    @jit
    def gather_nn(src, M, out):
        n0, n1, n2 = out.shape
        s0, s1, s2 = src.shape
        for i in nb.prange(n0):
            for j in range(n1):
                bx = M[0, 0] * i + M[0, 1] * j + M[0, 3]
                by = M[1, 0] * i + M[1, 1] * j + M[1, 3]
                bz = M[2, 0] * i + M[2, 1] * j + M[2, 3]
                for k in range(n2):
                    x = int(np.floor(bx + M[0, 2] * k + 0.5))
                    y = int(np.floor(by + M[1, 2] * k + 0.5))
                    z = int(np.floor(bz + M[2, 2] * k + 0.5))
                    if x >= 0 and y >= 0 and z >= 0 and x < s0 and y < s1 and z < s2:
                        out[i, j, k] = src[x, y, z]
                    else:
                        out[i, j, k] = 0

    @jit
    def gather_cubic(coef, M, flat, n1, n2, out):
        # cubic B-spline interpolation of prefiltered coefficients at the voxels (flat C-order
        # indices) of a target grid of shape (., n1, n2); M maps target voxels to coefficient voxels
        s0, s1, s2 = coef.shape
        for n in nb.prange(flat.shape[0]):
            i = flat[n] // (n1 * n2)
            j = (flat[n] // n2) % n1
            k = flat[n] % n2
            p = np.empty(3)
            for d in range(3):
                p[d] = M[d, 0] * i + M[d, 1] * j + M[d, 2] * k + M[d, 3]
            x0 = int(np.floor(p[0]))
            y0 = int(np.floor(p[1]))
            z0 = int(np.floor(p[2]))
            if x0 < 1 or y0 < 1 or z0 < 1 or x0 + 2 >= s0 or y0 + 2 >= s1 or z0 + 2 >= s2:
                out[n] = np.nan
                continue
            w = np.empty((3, 4))
            for d in range(3):
                t = p[d] - np.floor(p[d])
                a = 1.0 - t
                w[d, 0] = a * a * a / 6.0
                w[d, 1] = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0
                w[d, 2] = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0
                w[d, 3] = t * t * t / 6.0
            acc = 0.0
            for a in range(4):
                for b in range(4):
                    wab = w[0, a] * w[1, b]
                    for c in range(4):
                        acc += wab * w[2, c] * coef[x0 - 1 + a, y0 - 1 + b, z0 - 1 + c]
            out[n] = acc

    @jit
    def splat(points, M, mask):
        # sets to 1 the voxels nearest to the points (world coordinates); M maps world to voxels
        s0, s1, s2 = mask.shape
        for n in nb.prange(points.shape[0]):
            x = int(np.floor(M[0, 0] * points[n, 0] + M[0, 1] * points[n, 1] + M[0, 2] * points[n, 2] + M[0, 3] + 0.5))
            y = int(np.floor(M[1, 0] * points[n, 0] + M[1, 1] * points[n, 1] + M[1, 2] * points[n, 2] + M[1, 3] + 0.5))
            z = int(np.floor(M[2, 0] * points[n, 0] + M[2, 1] * points[n, 1] + M[2, 2] * points[n, 2] + M[2, 3] + 0.5))
            if x >= 0 and y >= 0 and z >= 0 and x < s0 and y < s1 and z < s2:
                mask[x, y, z] = 1

    _KERNELS[cache] = (gather_nn, gather_cubic, splat)
    return _KERNELS[cache]


def _RunKernel(index, *args):
    try:
        return _kernels()[index](*args)
    except ImportError as e:
        # a cache entry written by this module under another import name (see _CacheKernels)
        print('MasterDomain: numba cache not usable (%s), compiling without it' % e)
        return _kernels(cache=False)[index](*args)


def GatherNearest(src, src_affine, dst_affine, dst_shape):
    '''Nearest-neighbour lookup of src (world affine src_affine) on the grid (dst_affine, dst_shape).'''
    M = np.ascontiguousarray(np.linalg.inv(src_affine) @ dst_affine, dtype=np.float64)
    out = np.empty(dst_shape, dtype=src.dtype)
    _RunKernel(0, np.ascontiguousarray(src), M, out)
    return out


def GatherCubic(coef, coef_affine, dst_affine, flat, dst_shape):
    '''
    Cubic B-spline values of the prefiltered coefficients coef (world affine coef_affine) at the
    voxels with flat (C-order) indices flat of the grid (dst_affine, dst_shape).
    Points without full support in coef are returned as NaN.
    '''
    M = np.ascontiguousarray(np.linalg.inv(coef_affine) @ dst_affine, dtype=np.float64)
    out = np.empty(flat.shape[0], dtype=np.float64)
    _RunKernel(1, np.ascontiguousarray(coef, dtype=np.float32), M,
               np.ascontiguousarray(flat, dtype=np.int64), int(dst_shape[1]), int(dst_shape[2]), out)
    return out


def ZeroUnusedCoefficients(coef, bone, margin=HU_COEF_SUPPORT):
    '''
    Set to 0, in place, the coefficients farther than margin voxels (per axis) from the bone mask
    (boolean, same grid as coef). Values evaluated at bone voxels do not change, and the zeros
    compress (ID_0082: 86% of the coefficients). Returns the fraction kept.
    '''
    from scipy import ndimage
    keep = bone.astype(np.uint8)
    for ax in range(3):  # cube dilation as three 1D maximum filters
        keep = ndimage.maximum_filter1d(keep, 2 * margin + 1, axis=ax, mode='constant', cval=0)
    coef[keep == 0] = 0
    return float(keep.mean())


def SplatPoints(points, affine, shape):
    '''uint8 mask of the grid (affine, shape) with the voxels nearest to the points set to 1.'''
    mask = np.zeros(shape, np.uint8)
    M = np.ascontiguousarray(np.linalg.inv(affine), dtype=np.float64)
    _RunKernel(2, np.ascontiguousarray(points), M, mask)
    return mask


def QuantizeCT(CTBone, CT_quantification):
    '''
    Quantize bone CT values (float32) on 2**CT_quantification-1 steps between their minimum and
    maximum, as the legacy Step 1: returns (UniqueHU, index of each value in UniqueHU).
    Equivalent to np.unique(qx) and np.searchsorted, with the same float32 arithmetic, but uses the
    integer quantization levels instead of sorting the values.
    '''
    maxData = CTBone.max()
    minData = CTBone.min()
    A = maxData - minData
    M = 2**CT_quantification - 1
    ResStep = A / M
    if A == 0:
        return np.array([minData], dtype=CTBone.dtype), np.zeros(CTBone.shape[0], np.uint32)
    levels = np.round((M / A) * (CTBone - minData))
    present = np.bincount(levels.astype(np.int64), minlength=M + 1) > 0
    used = np.flatnonzero(present)
    UniqueHU = ResStep * used.astype(CTBone.dtype) + minData
    lut = (np.cumsum(present) - 1).astype(np.uint32)
    return UniqueHU, lut[levels.astype(np.int64)]


def PrefocalCleanup(FinalMask, LocFocalPoint):
    '''
    Vectorized version of the legacy prefocal cleanup: along each beam-parallel line, brain
    voxels (4) located between the transducer side of the domain and the first bone voxel
    (2 or 3) found before the focal depth are relabelled as skin/soft tissue (1). The beam runs
    from high to low index along axis 2. Modifies FinalMask in place.
    '''
    view = FinalMask[:, :, ::-1]
    depth = FinalMask.shape[2] - 1 - int(LocFocalPoint[2])
    if depth <= 0:
        return FinalMask
    seg = view[:, :, :depth]
    isbone = (seg == 2) | (seg == 3)
    hasbone = isbone.any(axis=2)
    first = np.where(hasbone, isbone.argmax(axis=2), 0)
    kk = np.arange(depth, dtype=np.int64)[None, None, :]
    sel = (kk < first[:, :, None]) & hasbone[:, :, None] & (seg == 4)
    seg[sel] = 1
    return FinalMask
