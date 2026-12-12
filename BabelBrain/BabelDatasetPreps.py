'''
Tools to generate files for acoustic/viscoleastic simulations for TUS experiments

ABOUT:
     author        - Samuel Pichardo
     date          - June 23, 2021
     last update   - Sep 30, 2022

'''
import gc
import inspect
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from glob import glob
from pathlib import Path

import nibabel
import numpy as np
import numpy.linalg as npl
import pymeshfix
import pyvista as pv
import trimesh
# Only the classes used here: the `vtk` umbrella module loads every VTK module (~1 s).
from vtkmodules.vtkFiltersCore import vtkSmoothPolyDataFilter, vtkWindowedSincPolyDataFilter
from vtkmodules.vtkIOGeometry import vtkSTLWriter
from vtkmodules.vtkIOLegacy import vtkPolyDataReader
import yaml
from histoprint import print_hist, text_hist
from linetimer import CodeTimer
from nibabel import processing
from nibabel.affines import AffineError, to_matvec
from nibabel.imageclasses import spatial_axes_first
from nibabel.nifti1 import Nifti1Image
from scipy import ndimage
from scipy.spatial.transform import Rotation as R
from skimage.measure import label, regionprops
from trimesh import creation

# Artifact recording (see ArtifactIO.py); no-op unless BABEL_ARTIFACT_LOG is set.
try:
    from ArtifactIO import record as _rec_artifact
except Exception:
    def _rec_artifact(_p, **_k):
        return _p
# Faster .nii.gz writing (see FastGzip.py)
from FastGzip import save_nifti
try:
    import CTZTEProcessing
except:
    from . import CTZTEProcessing
try:
    from ConvMatTransform import (ReadTrajectoryBrainsight, itk_to_BSight,
                                  read_itk_affine_transform)
except:
    from .ConvMatTransform import (ReadTrajectoryBrainsight, itk_to_BSight,
                                   read_itk_affine_transform)
try:
    from FileManager import FileManager
except:
    from .FileManager import FileManager
try:
    import MasterDomain
except:
    from . import MasterDomain
from Utils.paths import resource_path

_IS_MAC = platform.system() == 'Darwin'


def smooth(inputModel, method='Laplace', iterations=30, laplaceRelaxationFactor=0.5, taubinPassBand=0.1, boundarySmoothing=True):
    """Smoothes surface model using a Laplacian filter or Taubin's non-shrinking algorithm.
    """
    if method == "Laplace":
      smoothing = vtkSmoothPolyDataFilter()
      smoothing.SetRelaxationFactor(laplaceRelaxationFactor)
    else:  # "Taubin"
      smoothing = vtkWindowedSincPolyDataFilter()
      smoothing.SetPassBand(taubinPassBand)
    smoothing.SetBoundarySmoothing(boundarySmoothing)
    smoothing.SetNumberOfIterations(iterations)
    smoothing.SetInputData(inputModel)
    smoothing.Update()
    
    return smoothing.GetOutput()

def MaskToStl(binmask,affine):
    #marching cubes does not cap the isosurface at the limits of the array, so a mask
    #touching the array boundary produces an open surface. Pad with one empty voxel layer
    #so there is always background to close against, and compensate the shift below.
    if os.environ.get('BABELBRAIN_TSUS_EXVIVO','0') != '0':
        #we just do this for the exact case of TSUS testing
        binmask=np.pad(binmask.astype(np.float32),1,mode='constant',constant_values=0.0)
        pvvol=pv.wrap(binmask)
    else:
        pvvol=pv.wrap(binmask.astype(np.float32))
    surface=pvvol.contour(isosurfaces=np.array([0.9]))
    
    with tempfile.TemporaryDirectory() as tmpdirname:
        surface.save(tmpdirname+os.sep+'__t.vtk')

        reader = vtkPolyDataReader()
        reader.SetFileName(tmpdirname+os.sep+'__t.vtk')
        reader.ReadAllFieldsOn()
        reader.Update()

        writer = vtkSTLWriter()
        writer.SetInputData(smooth(reader.GetOutput()))
        writer.SetFileName(tmpdirname+os.sep+'__t.stl')
        writer.SetFileTypeToBinary()
        writer.Update()
        writer.Write()

        meshsurface=trimesh.load_mesh(tmpdirname+os.sep+'__t.stl')
        if os.environ.get('BABELBRAIN_TSUS_EXVIVO','0') != '0':
            if not meshsurface.is_watertight:
                nOpen=len(trimesh.grouping.group_rows(meshsurface.edges_sorted,require_count=1))
                print('BABELBRAIN_TSUS_EXVIVO Warning: MaskToStl produced a non-watertight mesh, %i open edges' % nOpen)
            #undo the one-voxel padding applied before contouring
            nP=(affine[:3,:3]@(meshsurface.vertices-1.0).T).T
        else:
            nP=(affine[:3,:3]@meshsurface.vertices.T).T
        nP[:,0]+=affine[0,3]
        nP[:,1]+=affine[1,3]
        nP[:,2]+=affine[2,3]
        meshsurface.vertices=nP

        os.remove(tmpdirname+os.sep+'__t.vtk')
        os.remove(tmpdirname+os.sep+'__t.stl')
    return meshsurface

MedianFilter=None
MedianCOMPUTING_BACKEND=''
def InitMedianGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global MedianFilter
    global MedianCOMPUTING_BACKEND
    MedianFilter = Callback
    if COMPUTING_BACKEND==1:
        MedianCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        MedianCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        MedianCOMPUTING_BACKEND='Metal'
    else:
        MedianCOMPUTING_BACKEND='MLX'

VoxelizeFilter=None
VoxelizeCOMPUTING_BACKEND=''

def InitVoxelizeGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global VoxelizeFilter
    global VoxelizeCOMPUTING_BACKEND
    VoxelizeFilter = Callback
    if COMPUTING_BACKEND==1:
        VoxelizeCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        VoxelizeCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        VoxelizeCOMPUTING_BACKEND='Metal'
    else:
        VoxelizeCOMPUTING_BACKEND='MLX'

MapFilter=None
MapFilterCOMPUTING_BACKEND=''
def InitMappingGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global MapFilter
    global MapFilterCOMPUTING_BACKEND
    MapFilter = Callback
    if COMPUTING_BACKEND==1:
        MapFilterCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        MapFilterCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        MapFilterCOMPUTING_BACKEND='Metal'
    else:
        MapFilterCOMPUTING_BACKEND='MLX'

ResampleFilter=None
ResampleFilterCOMPUTING_BACKEND=''
def InitResampleGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global ResampleFilter
    global ResampleFilterCOMPUTING_BACKEND
    ResampleFilter = Callback
    if COMPUTING_BACKEND==1:
        ResampleFilterCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        ResampleFilterCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        ResampleFilterCOMPUTING_BACKEND='Metal'
    else:
        ResampleFilterCOMPUTING_BACKEND='MLX'

BinaryClosingFilter=None
BinaryClosingFilterCOMPUTING_BACKEND=''
def InitBinaryClosingGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global BinaryClosingFilter
    global BinaryClosingFilterCOMPUTING_BACKEND
    BinaryClosingFilter = Callback
    if COMPUTING_BACKEND==1:
        BinaryClosingFilterCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        BinaryClosingFilterCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        BinaryClosingFilterCOMPUTING_BACKEND='Metal'
    else:
        BinaryClosingFilterCOMPUTING_BACKEND='MLX'

LabelImage=None
LabelImageCOMPUTING_BACKEND=''
def InitLabelImageGPUCallback(Callback=None,COMPUTING_BACKEND=2):
    global LabelImage
    global LabelImageCOMPUTING_BACKEND
    LabelImage = Callback
    if COMPUTING_BACKEND==1:
        LabelImageCOMPUTING_BACKEND='CUDA'
    elif COMPUTING_BACKEND==2:
        LabelImageCOMPUTING_BACKEND='OpenCL'
    elif COMPUTING_BACKEND==3:
        LabelImageCOMPUTING_BACKEND='Metal'
    else:
        LabelImageCOMPUTING_BACKEND='MLX'

def ConvertMNItoSubjectSpace(M1_C,DataPath,T1Conformal_nii,bUseFlirt=True,PathSimnNIBS=''):
    '''
    Convert MNI coordinates to patient coordinates using SimbNIBS converted data
    
    M1_C is a [3] list or array of 3 MNI coordinates
    DataPath is the path to the main subject data directory where the XXXX_T1fs_conform.nii.gz SimbNIBS T1W output file is located
    T1Conformal_nii is the name of SimbNIBS T1W output file, such as SimbNIBS_LIFU_01_T1fs_conform.nii.gz
    
    bUseFlirt (default True) indicates if using FSL flirt as the tool to convert from MNI to subject coordinates, otherwise use 
    PathSimnNIBS path to mni2subject_coords SimnNIBS tool

    ABOUT:
         author        - Samuel Pichardo
         date          - Nov 27, 2021
         last update   - Nov 27, 2021
    
    '''
    if bUseFlirt:
        M1_MNI = '%f %f %f' % (M1_C[0],M1_C[1],M1_C[2])
        with open(DataPath+'mni.csv','w') as f:
            f.write(M1_MNI)
        rcmd=['$FSLDIR/bin/flirt','-in','T1Conformal_nii', '-ref', '$FSLDIR/data/standard/MNI152_T1_1mm', '-omat',
              DataPath+'anat2mni.xfm','-out','DataPath','anat_norm']
        print(rcmd)
        result = subprocess.run(rcmd,capture_output=True, text=True)
        print("stdout:", result.stdout)
        print("stderr:", result.stderr)
        if result.returncode !=0:
            raise SystemError("Something didn't work when trying to run flirt")

        rcmd =['$FSLDIR/bin/std2imgcoord', '-img',T1Conformal_nii,'-std','$FSLDIR/data/standard/MNI152_T1_1mm.nii',
               '-xfm',DataPath+'anat2mni.xfm', DataPath+'mni.csv']

        with open(DataPath+"natspace.tsv", 'w') as f:
            result=subprocess.run(rcmd, stdout=f,text=True)

        if result.returncode !=0:
            raise ValueError("Something didn't work when trying to convert from MNI to subject, check all paths are correct")

        with open(DataPath+'natspace.tsv','r') as f:
            subjectcoordinates=f.readlines()
        subjectcoordinates=np.asarray(subjectcoordinates[0].split('  ')).astype(float)

    else:
        M1_MNI = 'Generic,%f,%f,%f,M1'
        with open(DataPath+'mni.csv','w') as f:
            f.write(M1_MNI)
        rcmd = [PathSimnNIBS+"mni2subject_coords",'-m',DataPath+'m2m_SimbNIBS_LIFU_02/', '-s',
                DataPath+'mni.csv','-o',DataPath+'subject.csv']

        print(rcmd)
        result=subprocess.run(rcmd,capture_output=True, text=True)
        if result.returncode !=0:
            raise ValueError("Something didn't work when trying to convert from MNI to subject, check all paths are correct")
        with open(DataPath+'subject.csv','r') as f:
            subjectcoordinates=f.readlines()
        subjectcoordinates=np.asarray(subjectcoordinates[0].split(',')[1:4]).astype(float)
    print('MNI coordinates',M1_C)
    print('patient coordinates',subjectcoordinates)
    return subjectcoordinates

def DoIntersect(Mesh1,Mesh2,bForceUseBlender=False):
    # Fix broken meshes
    if Mesh1.body_count != 1:
        print('Mesh 1 is invalid... trying to fix')
        Mesh1 = FixMesh(Mesh1)
    if Mesh2.body_count != 1:
        print('Mesh 2 is invalid... trying to fix')
        Mesh2 = FixMesh(Mesh2)

    for mesh in [Mesh1,Mesh2]:
        if not mesh.is_volume:
            print("Mesh still broken, one last try to fix it")
            mesh.update_faces(mesh.unique_faces())
            mesh.update_faces(mesh.nondegenerate_faces())
            mesh.remove_unreferenced_vertices()
            mesh.merge_vertices()
            mesh.fix_normals()
            trimesh.repair.fill_holes(mesh) 
    
    # Perform intersection
    engine = 'blender' if bForceUseBlender else 'manifold'
    print(f"Performing intersection with {engine}")
    try:
        Mesh1_intersect = trimesh.boolean.intersection((Mesh1, Mesh2), engine=engine)
    except:
        print("Intersection failed, trying again without check_volume")
        Mesh1_intersect = trimesh.boolean.intersection((Mesh1, Mesh2), engine=engine, check_volume=False)

    # Check intersection is valid
    if Mesh1_intersect.is_empty:
        raise ValueError("Trajectory is outside headspace")    
    
    return Mesh1_intersect

def FixMesh(inmesh):
    with tempfile.TemporaryDirectory() as tmpdirname:
        inmesh.export(tmpdirname+os.sep+'__in.stl')
        pymeshfix.clean_from_file(tmpdirname+os.sep+'__in.stl', tmpdirname+os.sep+'__out.stl')
        fixmesh=trimesh.load_mesh(tmpdirname+os.sep+'__out.stl')
        os.remove(tmpdirname+os.sep+'__in.stl')
        os.remove(tmpdirname+os.sep+'__out.stl')
    return fixmesh

def RunMeshConv(reference,mesh,finalname,SimbNINBSRoot=''):
    scriptbase = os.path.join(resource_path(__file__), "ExternalBin", "SimbNIBSMesh")
    if sys.platform == 'linux' or _IS_MAC:
        if sys.platform == 'linux':
            shell='bash'
            path_script = os.path.join(resource_path(__file__), "ExternalBin/SimbNIBSMesh/run_linux.sh")
        elif _IS_MAC:
            shell='zsh'
            path_script = os.path.join(resource_path(__file__), "ExternalBin/SimbNIBSMesh/run_mac.sh")
        
        print("Starting MeshConv")
        result = subprocess.run(
                [shell,
                path_script,
                SimbNINBSRoot,
                scriptbase,
                reference,
                mesh,
                finalname], capture_output=True, text=True
        )
        print("stdout:", result.stdout)
        print("stderr:", result.stderr)
        result=result.returncode 
    else:
        path_script = os.path.join(resource_path(__file__), "ExternalBin", "SimbNIBSMesh", "run_win.bat")
        print('path_script for MeshConv',path_script)
        print("Starting MeshConv")
        result = subprocess.run(
                [path_script,
                SimbNINBSRoot,
                scriptbase,
                reference,
                mesh,
                finalname], capture_output=True, text=True,shell=True,
        )
        print("stdout:", result.stdout)
        print("stderr:", result.stderr)
        result=result.returncode 
    print("MeshConv Finished")

def ApplyFlipping(data,affine,bFlipINifti,bFlipJNifti):
    if bFlipINifti:
        print('Flipping I Direction of raw matrix in Nifti file')
        N_I = data.shape[0]
        data = np.ascontiguousarray(data[::-1,:, :])
        F = np.array([
            [-1,  0, 0, N_I - 1],
                [0,  1, 0, 0],
                [0,  0, 1, 0],
                [0,  0, 0, 1],
        ])
        affine = affine @ F
    if bFlipJNifti:
        print('Flipping J Direction of raw matrix in Nifti file')
        N_J = data.shape[1]
        data = np.ascontiguousarray(data[:, ::-1, :])
        F = np.array([
            [1,  0, 0, 0],
            [0, -1, 0, N_J - 1],
            [0,  0, 1, 0],
            [0,  0, 0, 1],
        ])
        affine = affine @ F
    return data,affine
    
        
def _ReadTrajectoryMatrix(Mat4Trajectory,TrajectoryType,TrajectoryNumber):
    '''4x4 trajectory matrix (rotation and target location) from an array or an exported file.'''
    if type(Mat4Trajectory) is np.ndarray:
        print('Mat4Trajectory passed as an array')
        RMat=Mat4Trajectory.copy()
        if len(RMat.shape)==3: #multi trajectory
            RMat=RMat[:,:,TrajectoryNumber]
    else:
        if TrajectoryType =='brainsight':
            print('*'*40+'\n Reading orientation and target location directly from Brainsight export\n'+'*'*40)
            RMat=ReadTrajectoryBrainsight(Mat4Trajectory)
            if len(RMat.shape)==3: #multi trajectory
                RMat=RMat[:,:,TrajectoryNumber]
        elif TrajectoryType =='slicer':
            inMat=read_itk_affine_transform(Mat4Trajectory)
            if len(inMat.shape)==3: #multi trajectory
                inMat=inMat[:,:,TrajectoryNumber]
            #we add this as in Brainsight the needle for trajectory starts at with a vector pointing 
            #to the feet direction , while in SlicerIGT it starts with a vector towards the head
            print('*'*40+'\n Reading orientation and target location directly from Slicer export\n'+'*'*40)
            RMat = itk_to_BSight(inMat)
        else:
            raise ValueError("Trajectory type not supported yet: "+TrajectoryType)
    return RMat

def _GenerateCharmMeshes(S1_file_manager,bTVUS_OPERATION):
    '''
    Skin, CSF and skull surface meshes from the charm label volume, saved as the STL files of the
    SimNIBS folder. Returns the head mask (SimpleITK) used by the ZTE/PETRA processing.
    '''
    inputfilenames = S1_file_manager.input_files
    outputfilenames = S1_file_manager.output_files
    charminput = inputfilenames['SimbNIBSinput']
    charm = S1_file_manager.load_file(charminput)
    charmdata=np.ascontiguousarray(charm.get_fdata(dtype=np.float32))[:,:,:,0]
    AllTissueRegion=charmdata>0 #this mimics what the old headreco does for skin
    
    tissues = S1_file_manager.load_file(charminput)
    tissues = S1_file_manager.nibabel_to_sitk(tissues)
    TMaskItk = tissues > 0

    BoneRegion=(charmdata>0) & (charmdata!=5) #this mimics what the old headreco does for bone
    CSFRegion=(charmdata==1) | (charmdata==2) | (charmdata==3) | (charmdata==9) #this mimics what the old headreco does for skin
    if bTVUS_OPERATION and os.environ.get('BABELBRAIN_TSUS_EXVIVO','0') != '0':
        print('BABELBRAIN_TSUS_EXVIVO:Using eroded AllTissueRegion for CSF region')
        CSFRegion=ndimage.binary_erosion(AllTissueRegion,iterations=10) # for ex vivo, we just do a dummy region
    with CodeTimer("CTS:L3:S1: charm surface recon",unit='s'):
        skin_mesh=MaskToStl(AllTissueRegion,charm.affine)
        csf_mesh=MaskToStl(CSFRegion,charm.affine)
        skull_mesh=MaskToStl(BoneRegion,charm.affine)
        
        if skin_mesh.body_count != 1:
            print('skin_mesh is invalid... trying to fix')
            skin_mesh = FixMesh(skin_mesh)
        S1_file_manager.save_file(file_data=skin_mesh,filename=outputfilenames['Skin_STL'])

        if csf_mesh.body_count != 1:
            print('csf_mesh is invalid... trying to fix')
            csf_mesh = FixMesh(csf_mesh)
        S1_file_manager.save_file(file_data=csf_mesh,filename=outputfilenames['CSF_STL'])

        if skull_mesh.body_count != 1:
            print('skull_mesh is invalid... trying to fix')
            skull_mesh = FixMesh(skull_mesh)
        S1_file_manager.save_file(file_data=skull_mesh,filename=outputfilenames['Skull_STL'])

    S1_file_manager.save_file(file_data=None,filename=outputfilenames['ReuseSimbNIBS'],precursor_files=inputfilenames.values())
    gc.collect()
    return TMaskItk

def _CTInT1Space(S1_file_manager,T1Conformal_nii,TMaskItk,CTType,ElastixOptimizer,
                 bInvertZTE=False,
                 PetraMRIPeakDistance=50,
                 PetraNPeaks=2,
                 bGeneratePETRAHistogram=False,
                 PETRASlope=-2080.0,
                 PETRAOffset=2133.2,
                 ZTESlope=-2085.0,
                 ZTEOffset=2329.0):
    '''
    CT-type input in T1W space: bias correction, coregistration and pseudo-CT conversion for
    ZTE/PETRA, coregistration for CT/density maps. This is the expensive part (elastix, N4).
    '''
    if CTType in [2,3]:
        print('Processing ZTE/PETRA to pCT')
        bIsPetra = CTType==3
        with CodeTimer("CTS:L3:S1: Bias and coregistration ZTE/PETRA to T1",unit='s'):
            rT1,rZTE = CTZTEProcessing.BiasCorrecAndCoreg(T1Conformal_nii,
                                                          TMaskItk,
                                                          S1_file_manager,
                                                          ElastixOptimizer,
                                                          bIsPetra=bIsPetra,
                                                          bInvertZTE=bInvertZTE)
        with CodeTimer("CTS:L3:S1: Conversion ZTE/PETRA to pCT",unit='s'):
            rCT = CTZTEProcessing.ConvertZTE_PETRA_pCT(rT1,
                                                       rZTE,
                                                       TMaskItk,
                                                       S1_file_manager,
                                                       bIsPetra=bIsPetra,
                                                       PetraMRIPeakDistance=PetraMRIPeakDistance,
                                                       PetraNPeaks=PetraNPeaks,
                                                       bGeneratePETRAHistogram=bGeneratePETRAHistogram,
                                                       PETRASlope=PETRASlope,
                                                       PETRAOffset=PETRAOffset,
                                                       ZTESlope=ZTESlope,
                                                       ZTEOffset=ZTEOffset)
        gc.collect()
    else:
        with CodeTimer("CTS:L3:S1: Coregistration CT to T1",unit='s'):
            rCT = CTZTEProcessing.CTCorreg(T1Conformal_nii,
                                           S1_file_manager,
                                           ElastixOptimizer,
                                           ResampleFilter,
                                           ResampleFilterCOMPUTING_BACKEND)
        gc.collect()
    return rCT

def _CTInT1OutputFile(CTType,CoregCT_MRI,inputfilenames,outputfilenames):
    '''File holding the CT-type input in T1W space once _CTInT1Space has run (the legacy reuse path loads the same file).'''
    if CTType in [2,3]:
        return outputfilenames['pCTfname']
    if CoregCT_MRI == 0:
        return inputfilenames['ExtraScan']
    if CoregCT_MRI == 1:
        return outputfilenames['CTInT1W']
    return outputfilenames['T1WinCT']

#process first with SimbNIBS
def _GetSkullMaskLegacy(SimbNIBSDir='4007/4007_keep/m2m_4007_keep/',
                                SimbNIBSType='charm',# indicate if processing was done with charm or headreco
                                T1Source_nii ='4007/4007_keep/m2m_4007_keep/T1.nii.gz',
                                T1Conformal_nii='4007/4007_keep/m2m_4007_keep/T1fs_conform.nii.gz', #be sure it is the conformal 
                                CT_or_ZTE_input=None,
                                CTType = 0,
                                CoregCT_MRI=0, #if using CT, 0 does not coreg (assuming this was done previously), 1 from CT to MRI
                                ZTERange=(0.1,0.6),
                                HUThreshold=300.0,
                                HUCapThreshold=2100.0,
                                CT_quantification=10, #bits
                                Mat4Trajectory=None, #path to file containing trajectory information or 4x4 ndarray
                                TrajectoryType='brainsight', #only used if Mat4Trajectory is a path                     
                                Foc=135.0, #Tx focal length
                                TxDiam=157.0, # Tx aperture diameter used for FOV subvolume
                                Location=[27.5, -42, 42],#RAS location of target ,
                                TrabecularProportion=0.8, #proportion of trabecular bone
                                SpatialStep=1500/500e3/9*1e3, #step of mask to reconstruct , mm
                                prefix='', #Id to add to output file for identification
                                bPlot=True,
                                bForceFullRecalculation=False,
                                bForceUseBlender=False, # we use manifol3d by default, but we let open to use blender as backup
                                factorEnlargeRadius=1.05,
                                bApplyBOXFOV=False,
                                FOVDiameter=60.0, # diameter for  manual FOV
                                FOVLength=300.0, # lenght FOV
                                ElastixOptimizer='AdaptiveStochasticGradientDescent',
                                bDisableCTMedianFilter=False,
                                PetraMRIPeakDistance=50,
                                PetraNPeaks=2,
                                bInvertZTE=False,
                                bGeneratePETRAHistogram=False,
                                bSegmentBrainTissue=False,
                                SimbNINBSRoot='',
                                PETRASlope=-2080.0,
                                PETRAOffset=2133.2,
                                ZTESlope=-2085.0,
                                ZTEOffset=2329.0,
                                DensityThreshold=1200.0, #this is in case the input data is rather a density map
                                DeviceName='',
                                bMaximizeBoneRim=False,
                                bSaveCTMaximized=False,
                                bExtractAirRegions=True,
                                TrajectoryNumber=0,
                                RegionAirCT=[-1200,-400],#created reduced FOV
                                bTVUS_OPERATION=False,  #enable TVUS pre-processing mode
                                bFlipINifti=False,
                                bFlipJNifti=False): #created reduced FOV
    '''
    Generate masks for acoustic/viscoelastic simulations. 
    It creates an Nifti file that is in subject space using as main inputs the output files of the headreco tool and location of coordinates where focal point is desired
    
    
    ABOUT:
         author        - Samuel Pichardo
         date          - June 23, 2021
         last update   - Nov 27, 2021
    
    '''
    print('Starting Masking Process')
    
    if CTType==4:
        TypeThresold=DensityThreshold
    else:
        TypeThresold=HUThreshold

    # Create file manager for step 1
    S1_file_manager = FileManager(simNIBS_dir = SimbNIBSDir,
                                    simbNIBS_type = SimbNIBSType,
                                    T1_fname = T1Source_nii,
                                    T1_iso_fname = T1Conformal_nii,
                                    extra_scan_fname = CT_or_ZTE_input,
                                    prefix = prefix,
                                    current_CT_type = CTType,
                                    coreg = CoregCT_MRI,
                                    current_HUT = TypeThresold,
                                    current_pCT_range = ZTERange)

    inputfilenames = S1_file_manager.input_files
    outputfilenames = S1_file_manager.output_files

    if bSegmentBrainTissue:
        mshfile = glob(os.path.join(SimbNIBSDir,'*.msh'))
        if len(mshfile)!=1:
            raise RuntimeError("There should be one (and only one) .msh file at " + SimbNIBSDir)
        mshfile=mshfile[0]

    #load T1W
    T1Conformal = S1_file_manager.load_file(T1Conformal_nii)
    baseaffine=T1Conformal.affine.copy()
    print('baseaffine',baseaffine,"\n")
    #sanity test to verify we have an isotropic scan
    assert(np.allclose(np.array(T1Conformal.header.get_zooms()),np.ones(3),rtol=1e-3))
    
    baseaffine[0,0]*=SpatialStep
    baseaffine[1,1]*=SpatialStep
    baseaffine[2,2]*=SpatialStep

    skull_stl=outputfilenames['Skull_STL']
    csf_stl=outputfilenames['CSF_STL']
    skin_stl=outputfilenames['Skin_STL']

    if bTVUS_OPERATION:
        print('CTS:L3:S1: Running TVUS (Trans Spine Ultrasound Stimulation) pre-processing mode')
    
    if bForceFullRecalculation==False:
        with CodeTimer("CTS:L3:S1: Checking if previously generated files can be reused", unit="s"):
            bReuseFiles, prevoutputfilenames = S1_file_manager.check_reuse_files(inputfilenames,outputfilenames)
    else:
        bReuseFiles=False
    print(f"bReuseFiles, bForceFullRecalculation: {bReuseFiles,bForceFullRecalculation}")

    if SimbNIBSType=='charm':
        if bReuseFiles:
            tissues = S1_file_manager.load_file(inputfilenames['SimbNIBSinput'])
            tissues = S1_file_manager.nibabel_to_sitk(tissues)
            TMaskItk = tissues > 0
        else:
            #while charm is much more powerful to segment skull regions, we need to calculate the meshes ourselves
            TMaskItk = _GenerateCharmMeshes(S1_file_manager,bTVUS_OPERATION)
    else:
        tissues = S1_file_manager.load_file(inputfilenames['SimbNIBSinput'])
        tissues = S1_file_manager.nibabel_to_sitk(tissues)
        TMaskItk = tissues > 0
        S1_file_manager.save_file(file_data=None,filename=outputfilenames['ReuseSimbNIBS'],precursor_files=inputfilenames.values())

    #building a cone object representing acoustic beam pointing to desired location
    RadCone=TxDiam/2*factorEnlargeRadius
    if type(Foc) is tuple:
        Foc=Foc[0]
    HeightCone=np.sqrt(Foc**2-RadCone**2)
    print('HeightCone',HeightCone)
    
    InVAffine=np.linalg.inv(baseaffine)

    RMat=_ReadTrajectoryMatrix(Mat4Trajectory,TrajectoryType,TrajectoryNumber)

    print('Trajectory Matrix\n',RMat)
    Location=RMat[:3,3].tolist()
    print('Location',Location)
    #Ok maybe a bit too lacking of simplification..... 
    TransformationCone=np.eye(4)
    TransformationCone[2,2]=-1
    OrientVec=np.array([0,0,1]).reshape((1,3))
    TransformationCone[0,3]=Location[0]
    TransformationCone[1,3]=Location[1]
    TransformationCone[2,3]=Location[2]+HeightCone
    Cone=creation.cone(RadCone,HeightCone)
    Cone.apply_transform(TransformationCone.copy())

    TransformationCone[2,3]=Location[2]
   
    TransformationCone=np.eye(4)
    TransformationCone[0,3]=-Location[0]
    TransformationCone[1,3]=-Location[1]
    TransformationCone[2,3]=-Location[2]

    Cone.apply_transform(TransformationCone)
    
    RMat=RMat[:3,:3]
    
    TransformationCone=np.eye(4)
    TransformationCone[0,3]=Location[0]
    TransformationCone[1,3]=Location[1]
    TransformationCone[2,3]=Location[2]
    
    TransformationCone[0:3,0:3]=RMat

    Cone.apply_transform(TransformationCone)
    Cone.export(os.path.split(skin_stl)[0]+'/cone.stl')

    CumulativeTransform=TransformationCone.copy()

    print('Final RMAT')
    print(RMat)
    
    skin_mesh = S1_file_manager.load_file(skin_stl)
    #we intersect the skin region with a cone region oriented in the same direction as the acoustic beam
    skin_mesh =DoIntersect(skin_mesh,Cone,bForceUseBlender=bForceUseBlender)

    #we obtain the list of Cartesian voxels inside the skin region intersected by the cone    
    with CodeTimer("CTS:L3:S1: voxelization ",unit='s'):
        if VoxelizeFilter is None:  
            skin_grid = skin_mesh.voxelized(SpatialStep,max_iter=30).fill().points
        else:
            skin_grid = VoxelizeFilter(skin_mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)
        gc.collect()
    
    x_vec=np.arange(skin_grid[:,0].min(),skin_grid[:,0].max()+SpatialStep,SpatialStep)
    y_vec=np.arange(skin_grid[:,1].min(),skin_grid[:,1].max()+SpatialStep,SpatialStep)
    z_vec=np.arange(skin_grid[:,2].min(),skin_grid[:,2].max()+SpatialStep,SpatialStep)
    
    Corner1=np.array([x_vec[0],y_vec[0],z_vec[0],1]).reshape((4,1))
    Corner2=np.array([x_vec[-1],y_vec[-1],z_vec[-1],1]).reshape((4,1))

    #we will produce one dataset (used only for sanity tests)
    # with the same orientation as the T1 scan and just enclosing the list of points intersected
    AffIJKCorners=np.floor(np.dot(InVAffine,np.hstack((Corner1,Corner2)))).astype(np.int64).T
    AffIJKCornersMin=np.min(AffIJKCorners,axis=0).reshape((4,1))
    NewOrig=np.dot(baseaffine,AffIJKCornersMin)
    
    baseaffine[:,3]=NewOrig.flatten()
    
    
    print('baseaffine',baseaffine)
    RMat4=np.eye(4)
    RMat4[:3,:3]=RMat*SpatialStep
    print('RMat4',RMat4)
   
    baseaffineRot=RMat4   
    
    
    print('baseaffineRot',baseaffineRot)
    
    InVAffine=np.linalg.inv(baseaffine)
    InVAffineRot=np.linalg.inv(baseaffineRot)

    XYZ=skin_grid
    #we make it a Nx4 array
    XYZ=np.hstack((XYZ,np.ones((XYZ.shape[0],1)))).T
    
    #now we prepare the new dataset that is perpendicular to the cone direction
    #first we calculate the indexes i,j,k
    AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
    NewOrig=baseaffineRot @np.array([AffIJK[:,0].min(),AffIJK[:,1].min(),AffIJK[:,2].min(),1]).reshape((4,1))
    baseaffineRot[:,3]=NewOrig.flatten()
    InVAffineRot=np.linalg.inv(baseaffineRot)
    
    ALoc=np.ones((4,1))
    ALoc[:3,0]=np.array(Location)
    XYZ=np.hstack((XYZ,ALoc))
    AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
    
    LocFocalPoint=AffIJK[-1,:3] #we recover the location in pixels of the intended target
          
    ## This is the box that covers the minimal volume
    DimsBox=np.zeros((3))
    DimsBox[0:2]=FOVDiameter
    DimsBox[2]+=FOVLength
    TransformationBox=np.eye(4)

    BoxFOV=creation.box(DimsBox,
                        transform=TransformationBox)
    BoxFOV.apply_transform(CumulativeTransform)
    S1_file_manager.save_file(file_data=BoxFOV,filename=os.path.dirname(T1Conformal_nii)+os.sep+prefix+'_box_FOV.stl')
      
    ##################### And we repeat and complete data extraction
    baseaffine=T1Conformal.affine.copy()
    baseaffine[0,0]*=SpatialStep
    baseaffine[1,1]*=SpatialStep
    baseaffine[2,2]*=SpatialStep

    skull_mesh = S1_file_manager.load_file(skull_stl)
    csf_mesh = S1_file_manager.load_file(csf_stl)
    skin_mesh = S1_file_manager.load_file(skin_stl)

    if bApplyBOXFOV:
        skull_mesh=DoIntersect(skull_mesh,BoxFOV,bForceUseBlender=bForceUseBlender)
        gc.collect()
        csf_mesh  =DoIntersect(csf_mesh,  BoxFOV,bForceUseBlender=bForceUseBlender)
        gc.collect()
        skin_mesh =DoIntersect(skin_mesh, BoxFOV,bForceUseBlender=bForceUseBlender)
        gc.collect()
    
    #we first subtract to find the pure bone region
    if VoxelizeFilter is None:
        while(True):
            try:
                with CodeTimer("CTS:L3:S1: cpu skull voxelization",unit='s'):
                    skull_grid = skull_mesh.voxelized(SpatialStep*0.75,max_iter=30).fill().points.astype(np.float32)
                with CodeTimer("CTS:L3:S1: cpu voxelization",unit='s'):
                    csf_grid = csf_mesh.voxelized(SpatialStep*0.75,max_iter=30).fill().points.astype(np.float32)
                with CodeTimer("CTS:L3:S1: cpu voxelization",unit='s'):
                    skin_grid = skin_mesh.voxelized(SpatialStep*0.75,max_iter=30).fill().points.astype(np.float32)
                break
            except AttributeError as err:
                print("Repeating CSG boolean since once in while it returns an scene instead of a mesh....")
                print(err)
            else:
                raise err
    else:
        with CodeTimer("CTS:L3:S1: skull voxelization",unit='s'):
            skull_grid = VoxelizeFilter(skull_mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)
            gc.collect()
        with CodeTimer("CTS:L3:S1: brain voxelization",unit='s'):
            csf_grid = VoxelizeFilter(csf_mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)
            gc.collect()
        with CodeTimer("CTS:L3:S1: skin voxelization",unit='s'):
            skin_grid = VoxelizeFilter(skin_mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)
            gc.collect()
        
    
    #we obtain the list of Cartesian voxels in the whole skin region intersected by the cone    
        
    x_vec=np.arange(skin_grid[:,0].min(),skin_grid[:,0].max()+SpatialStep,SpatialStep)
    y_vec=np.arange(skin_grid[:,1].min(),skin_grid[:,1].max()+SpatialStep,SpatialStep)
    z_vec=np.arange(skin_grid[:,2].min(),skin_grid[:,2].max()+SpatialStep,SpatialStep)
    
    Corner1=np.array([x_vec[0],y_vec[0],z_vec[0],1]).reshape((4,1))
    Corner2=np.array([x_vec[-1],y_vec[-1],z_vec[-1],1]).reshape((4,1))
    
    #we will produce one dataset (used only for sanity tests)
    # with the same orientation as the T1 scan and just enclosing the list of points intersected
    AffIJKCorners=np.floor(np.dot(InVAffine,np.hstack((Corner1,Corner2)))).astype(np.int64).T
    AffIJKCornersMin=np.min(AffIJKCorners,axis=0).reshape((4,1))
    NewOrig=np.dot(baseaffine,AffIJKCornersMin)
    
    baseaffine[:,3]=NewOrig.flatten()
    
    
    print('baseaffine',baseaffine)
    baseaffineRot=baseaffine.copy()
    RMat4=np.eye(4)
    RMat4[:3,:3]=RMat*SpatialStep
    print('RMat4',RMat4)
    
    
    baseaffineRot=RMat4
    
    print('baseaffineRot',baseaffineRot)
    
    InVAffine=np.linalg.inv(baseaffine)
    InVAffineRot=np.linalg.inv(baseaffineRot)
    InVAffineRot=InVAffineRot.astype(skin_grid.dtype)    

    with CodeTimer("CTS:L3:S1: skin masking",unit='s'):
        XYZ=skin_grid
        XYZ=np.hstack((XYZ,np.ones((XYZ.shape[0],1),dtype=skin_grid.dtype))).T
        #now we prepare the new dataset that is perpendicular to the cone direction
        AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
        NewOrig=baseaffineRot @np.array([AffIJK[:,0].min(),AffIJK[:,1].min(),AffIJK[:,2].min(),1]).reshape((4,1))
        baseaffineRot[:,3]=NewOrig.flatten()
        InVAffineRot=np.linalg.inv(baseaffineRot)
        InVAffineRot=InVAffineRot.astype(skin_grid.dtype)
        del AffIJK
        ALoc=np.ones((4,1),dtype=skin_grid.dtype)
        ALoc[:3,0]=np.array(Location,dtype=skin_grid.dtype)
        XYZ=np.hstack((XYZ,ALoc))
        AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
        
        LocFocalPoint=AffIJK[-1,:3]
        
        BinMaskConformalSkinRot=np.zeros(np.max(AffIJK,axis=0)[:3]+1,np.int8)
        BinMaskConformalSkinRot[AffIJK[:,0],AffIJK[:,1],AffIJK[:,2]]=1

    del XYZ
    del skin_grid
    gc.collect()

    t0=time.time()
    with CodeTimer("CTS:L3:S1: skull masking",unit='s'):
        XYZ=skull_grid
        XYZ=np.hstack((XYZ,np.ones((XYZ.shape[0],1),dtype=skull_grid.dtype))).T
        AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
        BinMaskConformalSkullRot=np.zeros_like(BinMaskConformalSkinRot)
        inds=(AffIJK[:,0]<BinMaskConformalSkullRot.shape[0])&\
             (AffIJK[:,1]<BinMaskConformalSkullRot.shape[1])&\
             (AffIJK[:,2]<BinMaskConformalSkullRot.shape[2])
        AffIJK=AffIJK[inds,:]
        BinMaskConformalSkullRot[AffIJK[:,0],AffIJK[:,1],AffIJK[:,2]]=1
    del AffIJK
    del XYZ
    del skull_grid
    gc.collect()

    with CodeTimer("CTS:L3:S1: csf masking",unit='s'):
        XYZ=csf_grid
        XYZ=np.hstack((XYZ,np.ones((XYZ.shape[0],1),dtype=csf_grid.dtype))).T
        AffIJK=np.round(np.dot(InVAffineRot,XYZ)).astype(np.int64).T
        BinMaskConformalCSFRot=np.zeros(BinMaskConformalSkinRot.shape,np.uint8)
        inds=(AffIJK[:,0]<BinMaskConformalSkullRot.shape[0])&\
             (AffIJK[:,1]<BinMaskConformalSkullRot.shape[1])&\
             (AffIJK[:,2]<BinMaskConformalSkullRot.shape[2])
        AffIJK=AffIJK[inds,:]
        BinMaskConformalCSFRot[AffIJK[:,0],AffIJK[:,1],AffIJK[:,2]]=1
   
    del AffIJK
    del XYZ
    del csf_grid
    gc.collect()
    
    FinalMask=BinMaskConformalSkinRot

    #Now we deal if CT or ZTE has beegn given as input
    if CT_or_ZTE_input is  None:
        with CodeTimer("CTS:L3:S1: Final Mask gen without CT/ZTE", unit="s"):
            FinalMask[BinMaskConformalSkullRot==1]=2 #cortical
            FinalMask[BinMaskConformalCSFRot==1]=4#brain
    else:
        if bReuseFiles:
            # Grab previously generated mask
            try:
                fct = S1_file_manager.load_file(prevoutputfilenames['ReuseMask'])
        
                # Load in appropriate rCT and resave fct under current file name
                if CTType in [2,3]:
                    rCT = S1_file_manager.load_file(outputfilenames['pCTfname'])
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['pCTfname'])
                else:
                    if CoregCT_MRI == 0:
                        rCT = S1_file_manager.load_file(inputfilenames['ExtraScan'])
                        S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=[outputfilenames['ReuseSimbNIBS'],outputfilenames['Skull_STL'],outputfilenames['CSF_STL'],outputfilenames['Skin_STL']])
                    elif CoregCT_MRI == 1:
                        rCT = S1_file_manager.load_file(outputfilenames['CTInT1W'])
                        S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['CTInT1W'])
                    else:
                        rCT = S1_file_manager.load_file(outputfilenames['T1WinCT'])
                        S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['T1WinCT'])

                rCTdata=rCT.get_fdata(dtype=np.float32)
            except:
                print('Unable to reuse files, recalculating')
                bReuseFiles=False
        if not bReuseFiles:
            rCT = _CTInT1Space(S1_file_manager,T1Conformal_nii,TMaskItk,CTType,ElastixOptimizer,
                               bInvertZTE=bInvertZTE,
                               PetraMRIPeakDistance=PetraMRIPeakDistance,
                               PetraNPeaks=PetraNPeaks,
                               bGeneratePETRAHistogram=bGeneratePETRAHistogram,
                               PETRASlope=PETRASlope,
                               PETRAOffset=PETRAOffset,
                               ZTESlope=ZTESlope,
                               ZTEOffset=ZTEOffset)
            rCTdata=rCT.get_fdata(dtype=np.float32)
            hist = np.histogram(rCTdata[rCTdata>TypeThresold],bins=15)
            print('*'*40)
            if CTType in [1,2,3]:
                title = "CT HU"
            else:
                title= "Density"
            print_hist(hist, title=title, symbols=r"=",fg_colors="0",bg_colors="0",columns=80)
            if CTType in [1,2,3]:
                rCTdata[rCTdata>HUCapThreshold]=HUCapThreshold #we threshold only CT-type data

            fct=nibabel.Nifti1Image((rCTdata>TypeThresold).astype(np.float32), affine=rCT.affine)

            if CTType in [2,3]:
                S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['pCTfname'])
            else:
                if CoregCT_MRI == 0:
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=[outputfilenames['ReuseSimbNIBS'],outputfilenames['Skull_STL'],outputfilenames['CSF_STL'],outputfilenames['Skin_STL']])
                elif CoregCT_MRI == 1:
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['CTInT1W'])
                else:
                    S1_file_manager.save_file(file_data=fct,filename=outputfilenames['ReuseMask'],precursor_files=outputfilenames['T1WinCT'])            

        mask_nifti2 = nibabel.Nifti1Image(FinalMask, affine=baseaffineRot)

        ############
        with CodeTimer("CTS:L3:S1: CT extrapol",unit='s'):
            print('rCTdata range',rCTdata.min(),rCTdata.max())
            rCT = nibabel.Nifti1Image(rCTdata, rCT.affine, rCT.header)
            if ResampleFilter is None:
                nCT=processing.resample_from_to(rCT,mask_nifti2,mode='constant',cval=rCTdata.min())
            else:
                nCT=ResampleFilter(rCT,mask_nifti2,mode='constant',cval=rCTdata.min(),GPUBackend=ResampleFilterCOMPUTING_BACKEND)

            gc.collect()

            RatioCTVoxels=np.ceil(2.0/np.array(nCT.header.get_zooms())).astype(int) # 1 mm distance

            ndataCT=np.ascontiguousarray(nCT.get_fdata(dtype=np.float32))
            if CTType in [1,2,3]:
                ndataCT[ndataCT>HUCapThreshold]=HUCapThreshold
            print('ndataCT range',ndataCT.min(),ndataCT.max())
            
            if not bDisableCTMedianFilter:
                with CodeTimer("CTS:L3:S1: median filter CT/Density",unit='s'):
                    print('Theshold for bone',TypeThresold)
                    if MedianFilter is None:
                        fct=ndimage.median_filter(ndataCT>TypeThresold,7,mode='constant',cval=0)
                    else:
                        fct=MedianFilter(np.ascontiguousarray(ndataCT>TypeThresold).astype(np.uint8),7,GPUBackend=MedianCOMPUTING_BACKEND)
                    gc.collect()
            else:
                fct = ndataCT>TypeThresold
            
            sf2=np.round((np.ones(3)*5)/mask_nifti2.header.get_zooms()).astype(int)
            with CodeTimer("CTS:L3:S1: binary closing CT/Density",unit='s'):
                fct = BinaryClosingFilter(fct, structure=np.ones(sf2,dtype=int), GPUBackend=BinaryClosingFilterCOMPUTING_BACKEND)
                gc.collect()
            nfct=fct!=0

            with CodeTimer("CTS:L3:S1: label CT",unit='s'):
                if LabelImage is None:
                    label_img=label(nfct)
                else:
                    label_img = LabelImage(nfct, GPUBackend=LabelImageCOMPUTING_BACKEND)
                regions= regionprops(label_img)
                regions=sorted(regions,key=lambda d: d.area)
                nfct=label_img==regions[-1].label
                gc.collect()

            ndataCTForAir=ndataCT.copy()
            ndataCT[nfct==False]=0

        
        with CodeTimer("CTS:L3:S1: CT/Density binary_dilation",unit='s'):
            BinMaskConformalCSFRot= ndimage.binary_dilation(BinMaskConformalCSFRot,iterations=6)
            gc.collect()
    
        FinalMask[BinMaskConformalCSFRot]=4
        if not bTVUS_OPERATION:
            FinalMask[BinMaskConformalSkullRot==1]=4
        #brain
        FinalMask[nfct]=2  #bone
        #we do a cleanup of islands of skin that are isolated between the skull region and brain region, we assume all except the largest one are brain tissue
        with CodeTimer("CTS:L3:S1: Labeling",unit='s'):
            if LabelImage is None:
                label_img = label(FinalMask==1)
            else:
                label_img = LabelImage(FinalMask==1, GPUBackend=LabelImageCOMPUTING_BACKEND)
            gc.collect()
        
        with CodeTimer("CTS:L3:S1: regionprops",unit='s'):
            regions= regionprops(label_img)

        print("number of skin region islands", len(regions))
        regions=sorted(regions,key=lambda d: d.area)
        AllLabels=[]
        for l in regions[:-1]:
            if bApplyBOXFOV is  False:
                AllLabels.append(l.label)
            else:
                if l.area < 0.1*regions[-1].area: #in subvolumes, often the far field region is bigger than the near field
                    AllLabels.append(l.label)

        FinalMask[np.isin(label_img,np.array(AllLabels))]=4
            
        CTBone=ndataCT[nfct]
        CTBone[CTBone<TypeThresold]=TypeThresold #we cut off to avoid problems in acoustic sim
        ndataCT[nfct]=CTBone

        maxData=ndataCT[nfct].max()
        minData=ndataCT[nfct].min()
        
        A=maxData-minData
        M = 2**CT_quantification-1
        ResStep=A/M 
        qx = ResStep *  np.round( (M/A) * (ndataCT[nfct]-minData) )+ minData
        ndataCT[nfct]=qx
        UniqueHU=np.unique(ndataCT[nfct])
        print('Unique CT/Density values',len(UniqueHU))
        CTCalfname = os.path.dirname(T1Conformal_nii)+os.sep+prefix+'CT-cal.npz'
        S1_file_manager.save_file(file_data=None,filename=CTCalfname,UniqueHU=UniqueHU)

        with CodeTimer("CTS:L3:S1: Mapping unique values",unit='s'):
            if MapFilter is None:
                ndataCTMap=np.zeros(ndataCT.shape,np.uint32)
                for n,d in enumerate(UniqueHU):
                    ndataCTMap[ndataCT==d]=n
                ndataCTMap[nfct==False]=0
            else:
                ndataCTMap=MapFilter(ndataCT,nfct.astype(np.uint8),UniqueHU,GPUBackend=MapFilterCOMPUTING_BACKEND)

            gc.collect()

            nCT=nibabel.Nifti1Image(ndataCTMap, nCT.affine)

            ndataCTMap,finalCTaffine=ApplyFlipping(ndataCTMap, nCT.affine,bFlipINifti,bFlipJNifti)
            nCTFinal=nibabel.Nifti1Image(ndataCTMap, finalCTaffine)
            S1_file_manager.save_file(file_data=nCTFinal,filename=outputfilenames['CTfname'],precursor_files=outputfilenames['ReuseMask'])

        if bExtractAirRegions and not bTVUS_OPERATION:
            with CodeTimer("CTS:L3:S1: Extracting air regions",unit='s'):
                AirRegions=(ndataCTForAir >= RegionAirCT[0]) & (ndataCTForAir <= RegionAirCT[1])
                if MedianFilter is None:
                    AirRegions=ndimage.median_filter(AirRegions.astype(np.uint8),3)
                else:
                    AirRegions=MedianFilter(AirRegions.astype(np.uint8),3,GPUBackend=MedianCOMPUTING_BACKEND)

                if LabelImage is None:
                    label_img = label(AirRegions==1)
                else:
                    label_img = LabelImage(AirRegions==1, GPUBackend=LabelImageCOMPUTING_BACKEND)
                regions= regionprops(label_img)
                regions=sorted(regions,key=lambda d: d.area)
                AirRegions[label_img==regions[-1].label]=0 #we turn off air around head
                AirRegions,affineair=ApplyFlipping(AirRegions,nCT.affine,bFlipINifti,bFlipJNifti)
                AirRegions=nibabel.Nifti1Image(AirRegions, affineair)
                outname=os.path.dirname(T1Conformal_nii)+os.sep+prefix+'AirRegions.nii.gz'

                save_nifti(AirRegions,outname)
                _rec_artifact(outname)

    with CodeTimer("CTS:L3:S1: final median filter ",unit='s'):
        if CT_or_ZTE_input is not None:
            FinalMask[FinalMask==2]=1
        if MedianFilter is None:
            FinalMask=ndimage.median_filter(FinalMask.astype(np.uint8),7)
        else:
            FinalMask=MedianFilter(FinalMask.astype(np.uint8),7,GPUBackend=MedianCOMPUTING_BACKEND)
        gc.collect()
    if CT_or_ZTE_input is not None:
        FinalMask[nfct]=2

        with CodeTimer("CTS:L3:S1: Second Labeling",unit='s'):
            if LabelImage is None:
                label_img = label(FinalMask==1)
            else:
                label_img = LabelImage(FinalMask==1, GPUBackend=LabelImageCOMPUTING_BACKEND)
            gc.collect()
        
        with CodeTimer("CTS:L3:S1: second regionprops",unit='s'):
            regions= regionprops(label_img)

        print("second number of skin region islands", len(regions))
        regions=sorted(regions,key=lambda d: d.area)
        AllLabels=[]
        for l in regions[:-1]:
            if bApplyBOXFOV is  False:
                AllLabels.append(l.label)
            else:
                if l.area < 0.1*regions[-1].area: #in subvolumes, often the far field region is bigger than the near field
                    AllLabels.append(l.label)

        FinalMask[np.isin(label_img,np.array(AllLabels))]=4

    #we extract back the bone part
    BinMaskConformalSkullRot=FinalMask==2
    LineViewBone=BinMaskConformalSkullRot[LocFocalPoint[0],LocFocalPoint[1],LocFocalPoint[2]:]
    #we erode to establish the section of bone associated with trabecular
    DegreeErosion=int(np.round(LineViewBone.sum()*(1-TrabecularProportion)))
    print('DegreeErosion',DegreeErosion)
    if DegreeErosion !=0:
        Trabecula=ndimage.binary_erosion(BinMaskConformalSkullRot,iterations=DegreeErosion)
        FinalMask[Trabecula]=3 #trabecula
    else:
        print('*************'*4)
        print('WARNING '*4)
        print('Conditions indicate that the whole bone region is considered trabecular.')
        print('Consider reducing fraction of trabecular bone in Advanced options.')
        print('*************'*4)
        
        #in case it is 0, it means all layer is trabeclar
        FinalMask[BinMaskConformalSkullRot]=3 #trabecula
    
    FinalMask[LocFocalPoint[0],LocFocalPoint[1],LocFocalPoint[2]]=5 #focal point location

    if CT_or_ZTE_input is not None and not bTVUS_OPERATION:
        with CodeTimer("CTS:L3:S1: Final cleanup of prefocal region",unit='s'):
            FinalMask=np.flip(FinalMask,axis=2)
            Rloc = np.array(np.where(FinalMask==5)).flatten()
            for i in range(FinalMask.shape[0]):
                for j in range(FinalMask.shape[1]):
                    Line=FinalMask[i,j,:Rloc[2]]
                    bone = np.array(np.where((Line==2) | (Line==3))).flatten()
                    if len(bone)>0:
                        subline=Line[:bone.min()]
                        subline[subline==4]=1
                        FinalMask[i,j,:len(subline)]=subline
            
            FinalMask=np.flip(FinalMask,axis=2)

    if bSegmentBrainTissue and not bTVUS_OPERATION:

        # we just need an empty file to pass matrx size and affine
        emptyNifti =   nibabel.Nifti1Image(FinalMask*0, affine=baseaffineRot)

        with CodeTimer("CTS:L3:S1: Upscaling final tissue to recover GM and WM masks",unit='s'):
            with tempfile.TemporaryDirectory() as tmpdirname:
                ename=os.path.join(tmpdirname,'empty.nii.gz')
                save_nifti(emptyNifti,ename)
                outname = os.path.join(tmpdirname,'out.nii.gz')
                RunMeshConv(ename,mshfile,outname,SimbNINBSRoot=SimbNINBSRoot)
                upScaleMask=nibabel.load(outname).get_fdata().astype(np.int8)
                gc.collect()
        
        FinalMask2=FinalMask.copy()
        FinalMask2[upScaleMask==1]=6 #white matter
        FinalMask2[upScaleMask==2]=7 #gray matter
        FinalMask2[upScaleMask==3]=8 #CSF
        for n in range(6):
            if n!=4:
                FinalMask2[FinalMask==n]=n

        MaskData=FinalMask2
    else:
        MaskData=FinalMask

    MaskData,baseaffineRot=ApplyFlipping(MaskData,baseaffineRot,bFlipINifti,bFlipJNifti)

    mask_nifti2 = nibabel.Nifti1Image(MaskData, affine=baseaffineRot)
    
    outname=os.path.dirname(T1Conformal_nii)+os.sep+prefix+'BabelViscoInput.nii.gz'
    S1_file_manager.save_file(file_data=mask_nifti2,filename=outname)
    
    with CodeTimer("CTS:L3:S1: resampling T1 to mask",unit='s'):
        if ResampleFilter is None:
            T1Conformal=processing.resample_from_to(T1Conformal,mask_nifti2,mode='constant',order=0,cval=T1Conformal.get_fdata(dtype=np.float32).min())
        else:
            T1Conformal=ResampleFilter(T1Conformal,mask_nifti2,mode='constant',order=0,cval=T1Conformal.get_fdata(dtype=np.float32).min(),GPUBackend=ResampleFilterCOMPUTING_BACKEND)
        T1W_resampled_fname=os.path.dirname(T1Conformal_nii)+os.sep+prefix+'T1W_Resampled.nii.gz'
        S1_file_manager.save_file(file_data=T1Conformal,filename=T1W_resampled_fname)
    
    
    # Ensure all files have been saved before moving on
    S1_file_manager.shutdown()

    return FinalMask,S1_file_manager.output_files


###############################################################################################
# Step 1 with a master domain
#
# The trajectory-independent work (meshes, CT coregistration, segmentation cleanup, air regions,
# soft tissue labels) is done once per (subject inputs, frequency, PPW, skull imaging input) on a
# master domain in the T1W orientation, kept in <output folder>/MasterDomain_<Freq>_<PPW>_<CT>.
# Each trajectory then extracts its beam-aligned grid from the master by a lookup per voxel and
# only runs the steps that depend on the beam axis (trabecular layer, prefocal cleanup, focal
# marker, CT quantization). The outputs keep the names and formats of the legacy Step 1, so
# Step 2 and the GUI read them unchanged.
###############################################################################################

def GetSkullMaskFromSimbNIBSSTL(Frequency=None,BasePPW=None,bUseMasterDomain=None,**kargs):
    '''
    Generate the masks for the acoustic/viscoelastic simulations of one trajectory.

    Same keyword arguments as _GetSkullMaskLegacy, plus:

    Frequency, BasePPW : float, int, optional
        Name the master domain folder (MasterDomain_<Frequency>_<PPW>_<CT input>). Without them,
        the folder is named after SpatialStep. They do not change the computation.
    bUseMasterDomain : bool, optional
        False runs the legacy Step 1 (everything recomputed in the trajectory orientation).
        Default: master domain, unless the environment variable BABELBRAIN_LEGACY_STEP1 is set.

    Returns (FinalMask, output_files) as the legacy version.
    '''
    if not MasterDomain.IsMasterDomainEnabled(bUseMasterDomain):
        print('Step 1 legacy mode (no master domain)')
        return _GetSkullMaskLegacy(**kargs)
    bound = inspect.signature(_GetSkullMaskLegacy).bind(**kargs)
    bound.apply_defaults()
    return _GetSkullMaskMaster(dict(bound.arguments),Frequency=Frequency,BasePPW=BasePPW)


def _VoxelizePoints(mesh,SpatialStep):
    '''Points filling the mesh on a lattice of 0.75 x SpatialStep (as the legacy Step 1).'''
    if VoxelizeFilter is None:
        return mesh.voxelized(SpatialStep*0.75,max_iter=30).fill().points.astype(np.float32)
    return VoxelizeFilter(mesh,targetResolution=SpatialStep*0.75,GPUBackend=VoxelizeCOMPUTING_BACKEND)


def _LabelVolume(binmask,title):
    with CodeTimer("CTS:L3:S1: "+title,unit='s'):
        if LabelImage is None:
            label_img=label(binmask)
        else:
            label_img=LabelImage(binmask, GPUBackend=LabelImageCOMPUTING_BACKEND)
        gc.collect()
    return label_img


def _LargestLabel(label_img):
    areas=np.bincount(label_img.ravel())
    if areas.shape[0]<2:
        return 0
    return int(np.argmax(areas[1:])+1)


def _Median(data,size):
    if MedianFilter is None:
        return ndimage.median_filter(data.astype(np.uint8),size)
    return MedianFilter(np.ascontiguousarray(data).astype(np.uint8),size,GPUBackend=MedianCOMPUTING_BACKEND)


def _Resample(img,reference,**kwargs):
    if ResampleFilter is None:
        return processing.resample_from_to(img,reference,**kwargs)
    return ResampleFilter(img,reference,GPUBackend=ResampleFilterCOMPUTING_BACKEND,**kwargs)


def _MasterInputFiles(a,S1_file_manager):
    '''Input files whose content (SHA256) a master domain depends on.'''
    inputfilenames=S1_file_manager.input_files
    outputfilenames=S1_file_manager.output_files
    files={'T1W':a['T1Source_nii'],
           'SimbNIBS':inputfilenames['SimbNIBSinput']}
    if a['SimbNIBSType']!='charm':
        # headreco provides the meshes directly
        for k in ['Skin_STL','CSF_STL','Skull_STL']:
            files[k]=outputfilenames[k]
    if a['CT_or_ZTE_input'] is not None:
        files['CTInput']=a['CT_or_ZTE_input']
    if a['bSegmentBrainTissue'] and not a['bTVUS_OPERATION']:
        files['SimbNIBSmsh']=_FindMsh(a['SimbNIBSDir'])
    return files


def _FindMsh(SimbNIBSDir):
    mshfile = glob(os.path.join(SimbNIBSDir,'*.msh'))
    if len(mshfile)!=1:
        raise RuntimeError("There should be one (and only one) .msh file at " + SimbNIBSDir)
    return mshfile[0]


def _GetSkullMaskMaster(a,Frequency=None,BasePPW=None):
    print('Starting Masking Process (master domain)')
    TypeThresold = a['DensityThreshold'] if a['CTType']==4 else a['HUThreshold']

    S1_file_manager = FileManager(simNIBS_dir = a['SimbNIBSDir'],
                                  simbNIBS_type = a['SimbNIBSType'],
                                  T1_fname = a['T1Source_nii'],
                                  T1_iso_fname = a['T1Conformal_nii'],
                                  extra_scan_fname = a['CT_or_ZTE_input'],
                                  prefix = a['prefix'],
                                  current_CT_type = a['CTType'],
                                  coreg = a['CoregCT_MRI'],
                                  current_HUT = TypeThresold,
                                  current_pCT_range = a['ZTERange'])

    T1Conformal = S1_file_manager.load_file(a['T1Conformal_nii'])
    #sanity test to verify we have an isotropic scan
    assert(np.allclose(np.array(T1Conformal.header.get_zooms()),np.ones(3),rtol=1e-3))

    RMat=_ReadTrajectoryMatrix(a['Mat4Trajectory'],a['TrajectoryType'],a['TrajectoryNumber'])
    print('Trajectory Matrix\n',RMat)

    CTLabel=MasterDomain.CTInputLabel(a['CTType'],a['CT_or_ZTE_input'])
    OutputDir=os.path.dirname(a['T1Conformal_nii'])
    master_dir=os.path.join(OutputDir,MasterDomain.MasterDomainDirName(CTLabel,a['SpatialStep'],
                                                                       Frequency=Frequency,BasePPW=BasePPW))
    with CodeTimer("CTS:L3:S1: Checking master domain",unit='s'):
        request=MasterDomain.MasterRequest(_MasterInputFiles(a,S1_file_manager),
                                           MasterDomain.MasterParams(a,a['SpatialStep'],T1Conformal,a['SimbNIBSType']))
        if a['bForceFullRecalculation']:
            bValid,reasons,manifest=False,['full recalculation requested'],None
        else:
            bValid,reasons,manifest=MasterDomain.CheckMaster(master_dir,request)
    if bValid:
        print('Reusing master domain',master_dir)
    else:
        print('Building master domain',master_dir)
        for r in reasons:
            print('   reason:',r)
        with CodeTimer("CTS:L3:S1: Build master domain",unit='s'):
            manifest=_BuildMasterDomain(a,S1_file_manager,T1Conformal,master_dir,request,TypeThresold,CTLabel)

    with CodeTimer("CTS:L3:S1: Extract trajectory domain",unit='s'):
        FinalMask,outname=_ExtractTrajectoryDomain(a,S1_file_manager,T1Conformal,master_dir,manifest,RMat,TypeThresold)

    # Ensure all files have been saved before moving on
    S1_file_manager.shutdown()

    # written last: an output with a record is complete and was made with this trajectory
    MasterDomain.WriteJsonAtomic(MasterDomain.TrajectoryRecordName(outname),
                                 {'trajectory':RMat,
                                  'master_domain':os.path.basename(master_dir),
                                  'master_id':manifest['master_id'],
                                  'SpatialStep':a['SpatialStep'],
                                  'TrabecularProportion':a['TrabecularProportion'],
                                  'bApplyBOXFOV':a['bApplyBOXFOV'],
                                  'FOVDiameter':a['FOVDiameter'],
                                  'FOVLength':a['FOVLength'],
                                  'CT_quantification':a['CT_quantification'],
                                  'bFlipINifti':a['bFlipINifti'],
                                  'bFlipJNifti':a['bFlipJNifti'],
                                  'created':time.strftime('%Y-%m-%d %H:%M:%S')})
    output_files=dict(S1_file_manager.output_files)
    output_files['MasterDomain']=master_dir
    return FinalMask,output_files


def _BuildMasterDomain(a,S1_file_manager,T1Conformal,master_dir,request,TypeThresold,CTLabel):
    '''
    Compute the master domain: all the trajectory-independent Step 1 processing, on a grid in the
    T1W orientation with voxels of SpatialStep. The manifest is written last, after the data files.
    '''
    os.makedirs(master_dir,exist_ok=True)
    MasterDomain.InvalidateMaster(master_dir)

    inputfilenames = S1_file_manager.input_files
    outputfilenames = S1_file_manager.output_files
    SpatialStep=a['SpatialStep']
    CTType=a['CTType']
    CT_or_ZTE_input=a['CT_or_ZTE_input']
    bTVUS_OPERATION=a['bTVUS_OPERATION']
    bForce=a['bForceFullRecalculation']
    OutputDir=os.path.dirname(a['T1Conformal_nii'])
    if bTVUS_OPERATION:
        print('CTS:L3:S1: Running TVUS (Trans Spine Ultrasound Stimulation) pre-processing mode')

    #################### surface meshes (cached on the content of the SimNIBS segmentation)
    stl_files={'Skin_STL':outputfilenames['Skin_STL'],
               'CSF_STL':outputfilenames['CSF_STL'],
               'Skull_STL':outputfilenames['Skull_STL']}
    tissues = S1_file_manager.load_file(inputfilenames['SimbNIBSinput'])
    TMaskItk = S1_file_manager.nibabel_to_sitk(tissues) > 0
    if a['SimbNIBSType']=='charm':
        mesh_cache=MasterDomain.StageCache(os.path.join(a['SimbNIBSDir'],'babelbrain_meshes_cache.json'),'charm_meshes')
        mesh_inputs={'SimbNIBS':inputfilenames['SimbNIBSinput']}
        mesh_params={'bTVUS_OPERATION':bTVUS_OPERATION,
                     'BABELBRAIN_TSUS_EXVIVO':os.environ.get('BABELBRAIN_TSUS_EXVIVO','0')}
        bOK,why=(False,['full recalculation requested']) if bForce else mesh_cache.check(mesh_inputs,mesh_params,stl_files)
        if bOK:
            print('Reusing surface meshes')
        else:
            print('Calculating surface meshes:',', '.join(why))
            mesh_cache.invalidate()
            _GenerateCharmMeshes(S1_file_manager,bTVUS_OPERATION)
            for f in stl_files.values():
                S1_file_manager.wait_for_file(f)
            mesh_cache.record(mesh_inputs,mesh_params,stl_files)
    else:
        S1_file_manager.save_file(file_data=None,filename=outputfilenames['ReuseSimbNIBS'],precursor_files=inputfilenames.values())

    #################### CT-type input in T1W space (cached on content and parameters)
    rCT=None
    if CT_or_ZTE_input is not None:
        ct_out=_CTInT1OutputFile(CTType,a['CoregCT_MRI'],inputfilenames,outputfilenames)
        if CTType not in [2,3] and a['CoregCT_MRI']==0:
            rCT = S1_file_manager.load_file(ct_out) # already in T1W space
        else:
            ct_cache=MasterDomain.StageCache(os.path.join(OutputDir,'babelbrain_ct_cache_%s.json' % CTLabel),'ct_in_t1')
            ct_inputs={'T1W':a['T1Source_nii'],
                       'CTInput':CT_or_ZTE_input,
                       'SimbNIBS':inputfilenames['SimbNIBSinput']}
            ct_params={k:a[k] for k in ['CTType','CoregCT_MRI','ElastixOptimizer','ZTERange','bInvertZTE',
                                         'PetraMRIPeakDistance','PetraNPeaks','bGeneratePETRAHistogram',
                                         'PETRASlope','PETRAOffset','ZTESlope','ZTEOffset']}
            ct_params['T1Conformal_affine']=np.round(T1Conformal.affine,6)
            bOK,why=(False,['full recalculation requested']) if bForce else ct_cache.check(ct_inputs,ct_params,{'CTInT1':ct_out})
            if bOK:
                print('Reusing',CTLabel,'in T1W space:',ct_out)
                rCT = S1_file_manager.load_file(ct_out)
            else:
                print('Calculating',CTLabel,'in T1W space:',', '.join(why))
                ct_cache.invalidate()
                rCT = _CTInT1Space(S1_file_manager,a['T1Conformal_nii'],TMaskItk,CTType,a['ElastixOptimizer'],
                                   bInvertZTE=a['bInvertZTE'],
                                   PetraMRIPeakDistance=a['PetraMRIPeakDistance'],
                                   PetraNPeaks=a['PetraNPeaks'],
                                   bGeneratePETRAHistogram=a['bGeneratePETRAHistogram'],
                                   PETRASlope=a['PETRASlope'],
                                   PETRAOffset=a['PETRAOffset'],
                                   ZTESlope=a['ZTESlope'],
                                   ZTEOffset=a['ZTEOffset'])
                S1_file_manager.wait_for_file(ct_out)
                ct_cache.record(ct_inputs,ct_params,{'CTInT1':ct_out})
        rCTdata=rCT.get_fdata(dtype=np.float32)
        hist = np.histogram(rCTdata[rCTdata>TypeThresold],bins=15)
        print('*'*40)
        print_hist(hist, title="CT HU" if CTType in [1,2,3] else "Density", symbols=r"=",fg_colors="0",bg_colors="0",columns=80)
        if CTType in [1,2,3]:
            rCTdata[rCTdata>a['HUCapThreshold']]=a['HUCapThreshold'] #we threshold only CT-type data
        rCT = nibabel.Nifti1Image(rCTdata, rCT.affine, rCT.header)

    #################### master grid: T1W orientation, voxels of SpatialStep, covering the head
    skull_mesh = S1_file_manager.load_file(stl_files['Skull_STL'])
    csf_mesh = S1_file_manager.load_file(stl_files['CSF_STL'])
    skin_mesh = S1_file_manager.load_file(stl_files['Skin_STL'])
    with CodeTimer("CTS:L3:S1: master voxelization",unit='s'):
        skin_grid=_VoxelizePoints(skin_mesh,SpatialStep)
        skull_grid=_VoxelizePoints(skull_mesh,SpatialStep)
        csf_grid=_VoxelizePoints(csf_mesh,SpatialStep)
        gc.collect()

    RT1=T1Conformal.affine[:3,:3]/np.linalg.norm(T1Conformal.affine[:3,:3],axis=0)
    RMat4=np.eye(4)
    RMat4[:3,:3]=RT1*SpatialStep
    # the points filling the skin are inside its convex hull: the hull vertices give the extent
    hull=np.asarray(skin_mesh.convex_hull.vertices,dtype=np.float64)
    IJK=np.linalg.inv(RMat4)[:3,:3]@hull.T
    lo=np.floor(IJK.min(axis=1)).astype(np.int64)-MasterDomain.MASTER_PAD
    hi=np.ceil(IJK.max(axis=1)).astype(np.int64)+MasterDomain.MASTER_PAD
    del IJK
    shape=tuple(int(x) for x in (hi-lo+1))
    affineM=RMat4.copy()
    affineM[:3,3]=(RMat4@np.array([lo[0],lo[1],lo[2],1.0]))[:3]
    print('Master domain shape',shape,'affine\n',affineM)

    with CodeTimer("CTS:L3:S1: master masking",unit='s'):
        FinalMask=MasterDomain.SplatPoints(skin_grid,affineM,shape)
        BinMaskSkull=MasterDomain.SplatPoints(skull_grid,affineM,shape)
        BinMaskCSF=MasterDomain.SplatPoints(csf_grid,affineM,shape)
    del skin_grid,skull_grid,csf_grid
    gc.collect()

    air=None
    coef=None
    coef_affine=None
    if CT_or_ZTE_input is None:
        FinalMask[BinMaskSkull==1]=2 #cortical
        FinalMask[BinMaskCSF==1]=4 #brain
        with CodeTimer("CTS:L3:S1: final median filter ",unit='s'):
            FinalMask=_Median(FinalMask,7)
    else:
        mask_nifti=nibabel.Nifti1Image(FinalMask,affine=affineM)
        with CodeTimer("CTS:L3:S1: CT extrapol",unit='s'):
            nCT=_Resample(rCT,mask_nifti,mode='constant',cval=float(rCTdata.min()))
            ndataCT=np.ascontiguousarray(nCT.get_fdata(dtype=np.float32))
            del nCT
            if CTType in [1,2,3]:
                ndataCT[ndataCT>a['HUCapThreshold']]=a['HUCapThreshold']
            print('ndataCT range',ndataCT.min(),ndataCT.max())
            if not a['bDisableCTMedianFilter']:
                with CodeTimer("CTS:L3:S1: median filter CT/Density",unit='s'):
                    fct=_Median(ndataCT>TypeThresold,7)
            else:
                fct=ndataCT>TypeThresold
            sf2=np.round((np.ones(3)*5)/SpatialStep).astype(int)
            with CodeTimer("CTS:L3:S1: binary closing CT/Density",unit='s'):
                fct = BinaryClosingFilter(fct, structure=np.ones(sf2,dtype=int), GPUBackend=BinaryClosingFilterCOMPUTING_BACKEND)
            label_img=_LabelVolume(fct!=0,"label CT")
            nfct=label_img==_LargestLabel(label_img)
            del label_img,fct
            gc.collect()

        with CodeTimer("CTS:L3:S1: CT/Density binary_dilation",unit='s'):
            BinMaskCSF=ndimage.binary_dilation(BinMaskCSF,iterations=6)
        FinalMask[BinMaskCSF]=4
        if not bTVUS_OPERATION:
            FinalMask[BinMaskSkull==1]=4
        FinalMask[nfct]=2  #bone
        #islands of skin isolated between the skull and the brain are brain tissue, except the largest one
        label_img=_LabelVolume(FinalMask==1,"Labeling")
        FinalMask[(label_img>0)&(label_img!=_LargestLabel(label_img))]=4
        del label_img

        # continuous CT values as cubic B-spline coefficients, only around the bone (trajectory
        # extractions evaluate them at bone voxels)
        with CodeTimer("CTS:L3:S1: CT B-spline coefficients",unit='s'):
            nz=[np.nonzero(nfct.any(axis=ax))[0] for ax in [(1,2),(0,2),(0,1)]]
            clo=np.array([max(int(v[0])-MasterDomain.HU_COEF_PAD,0) for v in nz])
            chi=np.array([min(int(v[-1])+MasterDomain.HU_COEF_PAD+1,s) for v,s in zip(nz,shape)])
            coef=ndimage.spline_filter(ndataCT[clo[0]:chi[0],clo[1]:chi[1],clo[2]:chi[2]],order=3,
                                       output=np.float32,mode='mirror')
            # float16 halves the storage; it changes interpolated values by <1 HU (ID_0082: 0.06 HU on
            # average), below the CT quantization step
            if np.abs(coef).max()<60000:
                coef=coef.astype(np.float16)
            coef_affine=affineM.copy()
            coef_affine[:3,3]=(affineM@np.array([clo[0],clo[1],clo[2],1.0]))[:3]

        if a['bExtractAirRegions'] and not bTVUS_OPERATION:
            with CodeTimer("CTS:L3:S1: Extracting air regions",unit='s'):
                RegionAirCT=a['RegionAirCT']
                AirRegions=(ndataCT >= RegionAirCT[0]) & (ndataCT <= RegionAirCT[1])
                AirRegions=_Median(AirRegions,3)
                label_img=_LabelVolume(AirRegions==1,"label air regions")
                AirRegions[label_img==_LargestLabel(label_img)]=0 #we turn off air around head
                air=AirRegions!=0
                del label_img,AirRegions
        del ndataCT
        gc.collect()

        with CodeTimer("CTS:L3:S1: final median filter ",unit='s'):
            FinalMask[FinalMask==2]=1
            FinalMask=_Median(FinalMask,7)
        FinalMask[nfct]=2
        label_img=_LabelVolume(FinalMask==1,"Second Labeling")
        FinalMask[(label_img>0)&(label_img!=_LargestLabel(label_img))]=4
        del label_img,nfct
    del BinMaskSkull,BinMaskCSF
    gc.collect()

    soft=None
    if a['bSegmentBrainTissue'] and not bTVUS_OPERATION:
        emptyNifti = nibabel.Nifti1Image(np.zeros(shape,np.uint8), affine=affineM)
        with CodeTimer("CTS:L3:S1: Upscaling final tissue to recover GM and WM masks",unit='s'):
            with tempfile.TemporaryDirectory() as tmpdirname:
                ename=os.path.join(tmpdirname,'empty.nii.gz')
                save_nifti(emptyNifti,ename)
                outname = os.path.join(tmpdirname,'out.nii.gz')
                RunMeshConv(ename,_FindMsh(a['SimbNIBSDir']),outname,SimbNINBSRoot=a['SimbNINBSRoot'])
                soft=np.asarray(nibabel.load(outname).dataobj).astype(np.uint8)
                soft[soft>3]=0
                gc.collect()

    #################### save
    FinalMask=np.asarray(FinalMask,np.uint8)
    assert np.all(np.isin(np.unique(FinalMask),[0,1,2,4])), 'unexpected master labels'
    packed=FinalMask.copy()
    if soft is not None:
        packed|=(soft<<MasterDomain.SOFT_SHIFT).astype(np.uint8)
    if air is not None:
        packed|=(air.astype(np.uint8)<<MasterDomain.AIR_SHIFT)
    data={MasterDomain.LABELS_KEY:packed,MasterDomain.HULL_KEY:hull}
    if coef is not None:
        with CodeTimer("CTS:L3:S1: zeroing CT coefficients away from bone",unit='s'):
            off=np.round(np.linalg.inv(affineM)@coef_affine[:,3]).astype(int)[:3]
            bone=FinalMask[off[0]:off[0]+coef.shape[0],off[1]:off[1]+coef.shape[1],off[2]:off[2]+coef.shape[2]]==2
            nOutside=int((FinalMask==2).sum())-int(bone.sum())
            if nOutside>0:
                print('Warning: %i bone voxels outside the CT coefficients' % nOutside)
            kept=MasterDomain.ZeroUnusedCoefficients(coef,bone)
            del bone
            print('CT coefficients kept near bone: %.1f%%' % (100*kept))
        data[MasterDomain.HU_COEF_KEY]=coef
    with CodeTimer("CTS:L3:S1: saving master data",unit='s'):
        files=[MasterDomain.SaveMasterData(master_dir,data)]
    del data
    # labels for visual checks, in the convention of BabelViscoInput (6/7/8 = WM/GM/CSF)
    qa=FinalMask.copy()
    if soft is not None:
        qa[(FinalMask==4)&(soft>0)]=soft[(FinalMask==4)&(soft>0)]+5
    save_nifti(nibabel.Nifti1Image(qa,affine=affineM),os.path.join(master_dir,MasterDomain.QA_LABELS_NAME))
    del qa

    geometry={'affine':affineM,
              'shape':list(shape),
              'has_ct':coef is not None,
              'has_air':air is not None,
              'has_soft_tissue':soft is not None,
              'coef_affine':coef_affine,
              'coef_shape':None if coef is None else list(coef.shape),
              'coef_dtype':None if coef is None else str(coef.dtype),
              'hu_coef_support':None if coef is None else MasterDomain.HU_COEF_SUPPORT}
    manifest=MasterDomain.WriteMasterManifest(master_dir,request,geometry,files)
    print('Master domain written',master_dir)
    return manifest


def _ExportConeAndBox(a,S1_file_manager,RMat):
    '''Cone of the acoustic beam and FOV box as STL files, as the legacy Step 1 exports them.'''
    Location=RMat[:3,3].tolist()
    R3=RMat[:3,:3]
    CumulativeTransform=np.eye(4)
    CumulativeTransform[:3,:3]=R3
    CumulativeTransform[:3,3]=Location
    try:
        RadCone=a['TxDiam']/2*a['factorEnlargeRadius']
        Foc=a['Foc'][0] if type(a['Foc']) is tuple else a['Foc']
        HeightCone=np.sqrt(Foc**2-RadCone**2)
        TransformationCone=np.eye(4)
        TransformationCone[2,2]=-1
        TransformationCone[0,3]=Location[0]
        TransformationCone[1,3]=Location[1]
        TransformationCone[2,3]=Location[2]+HeightCone
        Cone=creation.cone(RadCone,HeightCone)
        Cone.apply_transform(TransformationCone.copy())
        TransformationCone=np.eye(4)
        TransformationCone[:3,3]=-np.array(Location)
        Cone.apply_transform(TransformationCone)
        Cone.apply_transform(CumulativeTransform)
        Cone.export(os.path.split(S1_file_manager.output_files['Skin_STL'])[0]+'/cone.stl')
    except Exception as e:
        print('Warning: unable to export cone.stl',e)
    DimsBox=np.zeros((3))
    DimsBox[0:2]=a['FOVDiameter']
    DimsBox[2]+=a['FOVLength']
    BoxFOV=creation.box(DimsBox,transform=np.eye(4))
    BoxFOV.apply_transform(CumulativeTransform)
    S1_file_manager.save_file(file_data=BoxFOV,filename=os.path.dirname(a['T1Conformal_nii'])+os.sep+a['prefix']+'_box_FOV.stl')


def _ExtractTrajectoryDomain(a,S1_file_manager,T1Conformal,master_dir,manifest,RMat,TypeThresold):
    '''
    Beam-aligned domain of one trajectory from the master domain, and the processing that depends
    on the beam axis. Writes the legacy Step 1 outputs. Returns (FinalMask, mask file name).
    '''
    geo=manifest['geometry']
    affineM=np.array(geo['affine'],dtype=np.float64)
    SpatialStep=a['SpatialStep']
    CTType=a['CTType']
    bTVUS_OPERATION=a['bTVUS_OPERATION']
    bFlipINifti=a['bFlipINifti']
    bFlipJNifti=a['bFlipJNifti']
    OutputDir=os.path.dirname(a['T1Conformal_nii'])
    prefix=a['prefix']
    outputfilenames=S1_file_manager.output_files

    Location=RMat[:3,3].tolist()
    print('Location',Location)
    _ExportConeAndBox(a,S1_file_manager,RMat)

    hull=MasterDomain.LoadMasterArray(master_dir,MasterDomain.HULL_KEY)
    box=(a['FOVDiameter'],a['FOVLength']) if a['bApplyBOXFOV'] else None
    affineRot,shape,LocFocalPoint=MasterDomain.TrajectoryGrid(hull,RMat[:3,:3],SpatialStep,Location,box=box)
    print('Trajectory domain shape',shape,'affine\n',affineRot)
    if np.any(LocFocalPoint<0) or np.any(LocFocalPoint>=np.array(shape)):
        raise ValueError('The target location %s is outside the head domain' % str(Location))

    with CodeTimer("CTS:L3:S1: master lookup",unit='s'):
        packed=MasterDomain.GatherNearest(MasterDomain.LoadMasterArray(master_dir,MasterDomain.LABELS_KEY),
                                          affineM,affineRot,shape)
    FinalMask=packed & MasterDomain.TISSUE_MASK
    soft=(packed>>MasterDomain.SOFT_SHIFT) & MasterDomain.SOFT_MASK if geo['has_soft_tissue'] else None
    air=(packed>>MasterDomain.AIR_SHIFT) & 1 if geo['has_air'] else None
    del packed

    if geo['has_ct']:
        with CodeTimer("CTS:L3:S1: CT values and quantization",unit='s'):
            flat=np.flatnonzero(FinalMask==2)
            coef=MasterDomain.LoadMasterArray(master_dir,MasterDomain.HU_COEF_KEY)
            CTBone=MasterDomain.GatherCubic(coef,np.array(geo['coef_affine'],dtype=np.float64),affineRot,flat,shape).astype(np.float32)
            del coef
            nMissing=int(np.isnan(CTBone).sum())
            if nMissing>0:
                print('Warning: %i bone voxels without CT value, using the bone threshold' % nMissing)
                CTBone[np.isnan(CTBone)]=TypeThresold
            if CTType in [1,2,3]:
                CTBone[CTBone>a['HUCapThreshold']]=a['HUCapThreshold']
            CTBone[CTBone<TypeThresold]=TypeThresold #we cut off to avoid problems in acoustic sim
            UniqueHU,CTIndex=MasterDomain.QuantizeCT(CTBone,a['CT_quantification'])
            print('Unique CT/Density values',len(UniqueHU))
            ndataCTMap=np.zeros(shape,np.uint32)
            ndataCTMap.ravel()[flat]=CTIndex
            del flat,CTBone,CTIndex
            CTCalfname = OutputDir+os.sep+prefix+'CT-cal.npz'
            S1_file_manager.save_file(file_data=None,filename=CTCalfname,UniqueHU=UniqueHU)
            ndataCTMap,finalCTaffine=ApplyFlipping(ndataCTMap,affineRot.copy(),bFlipINifti,bFlipJNifti)
            S1_file_manager.save_file(file_data=nibabel.Nifti1Image(ndataCTMap,finalCTaffine),filename=outputfilenames['CTfname'])
            del ndataCTMap
        if air is not None:
            AirRegions,affineair=ApplyFlipping(air.astype(np.uint8),affineRot.copy(),bFlipINifti,bFlipJNifti)
            outname=OutputDir+os.sep+prefix+'AirRegions.nii.gz'
            save_nifti(nibabel.Nifti1Image(AirRegions,affineair),outname)
            _rec_artifact(outname)

    #we erode the bone to establish the section associated with trabecular bone
    BinMaskBone=FinalMask==2
    LineViewBone=BinMaskBone[LocFocalPoint[0],LocFocalPoint[1],LocFocalPoint[2]:]
    DegreeErosion=int(np.round(LineViewBone.sum()*(1-a['TrabecularProportion'])))
    print('DegreeErosion',DegreeErosion)
    if DegreeErosion !=0:
        with CodeTimer("CTS:L3:S1: trabecular erosion",unit='s'):
            # erosion limited to the bone bounding box (plus the erosion depth): same result, less work
            nz=[np.nonzero(BinMaskBone.any(axis=ax))[0] for ax in [(1,2),(0,2),(0,1)]]
            sl=tuple(slice(max(int(v[0])-DegreeErosion-1,0),min(int(v[-1])+DegreeErosion+2,s)) for v,s in zip(nz,shape))
            Trabecula=ndimage.binary_erosion(BinMaskBone[sl],iterations=DegreeErosion)
            FinalMask[sl][Trabecula]=3 #trabecula
    else:
        print('*************'*4)
        print('WARNING '*4)
        print('Conditions indicate that the whole bone region is considered trabecular.')
        print('Consider reducing fraction of trabecular bone in Advanced options.')
        print('*************'*4)
        FinalMask[BinMaskBone]=3 #trabecula
    del BinMaskBone

    FinalMask[LocFocalPoint[0],LocFocalPoint[1],LocFocalPoint[2]]=5 #focal point location

    if geo['has_ct'] and not bTVUS_OPERATION:
        with CodeTimer("CTS:L3:S1: Final cleanup of prefocal region",unit='s'):
            MasterDomain.PrefocalCleanup(FinalMask,LocFocalPoint)

    if soft is not None:
        MaskData=FinalMask.copy()
        sel=(FinalMask==4)&(soft>0)
        MaskData[sel]=soft[sel]+5 #6 white matter, 7 gray matter, 8 CSF
        del sel
    else:
        MaskData=FinalMask

    MaskData,affineFinal=ApplyFlipping(MaskData,affineRot.copy(),bFlipINifti,bFlipJNifti)
    mask_nifti2 = nibabel.Nifti1Image(MaskData, affine=affineFinal)
    outname=OutputDir+os.sep+prefix+'BabelViscoInput.nii.gz'
    S1_file_manager.save_file(file_data=mask_nifti2,filename=outname)

    with CodeTimer("CTS:L3:S1: resampling T1 to mask",unit='s'):
        T1Res=_Resample(T1Conformal,mask_nifti2,mode='constant',order=0,cval=T1Conformal.get_fdata(dtype=np.float32).min())
        T1W_resampled_fname=OutputDir+os.sep+prefix+'T1W_Resampled.nii.gz'
        S1_file_manager.save_file(file_data=T1Res,filename=T1W_resampled_fname)

    return FinalMask,outname
