import sys
import platform
import traceback
import numpy as np
import nibabel
import importlib

# Artifact recording (see ArtifactIO.py); no-op unless BABEL_ARTIFACT_LOG is set.
try:
    from ArtifactIO import record as _rec_artifact
except Exception:
    def _rec_artifact(_p, **_k):
        return _p
# Faster .nii.gz writing (see FastGzip.py)
from FastGzip import save_nifti

def CalculateFieldProcess(queue,Target,TxSystem,**kargs):
    
    class InOutputWrapper(object):
       
        def __init__(self, queue, stdout=True):
            self.queue=queue
            if stdout:
                self._stream = sys.stdout
                sys.stdout = self
            else:
                self._stream = sys.stderr
                sys.stderr = self
            self._stdout = stdout

        def write(self, text):
            self.queue.put(text)

        def __getattr__(self, name):
            return getattr(self._stream, name)

        def __del__(self):
            try:
                if self._stdout:
                    sys.stdout = self._stream
                else:
                    sys.stderr = self._stream
            except AttributeError:
                pass
    
    geometry_type = kargs['geometry_type'] if 'geometry_type' in kargs else None
    if 'is_custom_tx' in kargs and kargs['is_custom_tx']:
        module_name = f"TranscranialModeling.babel_integration.integration_templates.babel_integration_{geometry_type}"
        RUN_SIM = importlib.import_module(module_name).RUN_SIM
    else:
        module_name = f"TranscranialModeling.babel_integration.{geometry_type}.babel_integration_{TxSystem}"
        try:
            RUN_SIM = importlib.import_module(module_name).RUN_SIM
        except ModuleNotFoundError as e:
            # Only an unknown device maps to "not supported"; a missing
            # dependency inside an existing module should surface as-is.
            if e.name is None or not module_name.startswith(e.name):
                raise
            raise ValueError("TX system " + TxSystem + " is not yet supported") from e

    if TxSystem in ['H317','TheraPhas','I12378','ATAC','R15148','R15646','R16081','IGT64_500','H301','DomeTx'] or geometry_type in ['flat_array_2D','focused_array','custom_3D']:
        if kargs['bDryRun']==False:
            stdout = InOutputWrapper(queue,True)
    else:
        stdout = InOutputWrapper(queue,True)
    print('CalculateFieldProcess parameters',Target,TxSystem,kargs)
    try:
        R=RUN_SIM()
        FilesSkull=R.RunCases(targets=Target, 
                        bTightNarrowBeamDomain=True,
                        bForceRecalc=True,
                        bDisplay=False,
                        TxSystem=TxSystem,
                        **kargs)
        bDryRun = False
        
        if 'bDryRun' in kargs:
            bDryRun=kargs['bDryRun']
        if kargs['bUseRayleighForWater']==False or bDryRun:
            if TxSystem in ['H317','TheraPhas','I12378','ATAC','R15148','R15646','R16081','IGT64_500','H301','DomeTx'] or geometry_type in ['flat_array_2D','focused_array','custom_3D']:
                kargs['bDoRefocusing']=False
                if kargs['XSteering']==0.0:
                    kargs['XSteering']=1e-6
            FilesWater=R.RunCases(targets=Target, 
                            bTightNarrowBeamDomain=True,
                            bForceRecalc=True,
                            bWaterOnly=True,
                            bDisplay=False,
                            TxSystem=TxSystem,
                            **kargs)
        if TxSystem in ['H317','I12378','ATAC','R15148','R15646','R16081','IGT64_500','H301','DomeTx'] or geometry_type in ['focused_array','custom_3D']:
            #we need to combine ac field files for display if using multipoint
            if kargs['MultiPoint'] is not None and kargs['bDryRun'] == False: 
                kargs['bDryRun'] = True
                FilesWater=R.RunCases(targets=Target, 
                            bTightNarrowBeamDomain=True,
                            bForceRecalc=True,
                            bWaterOnly=True,
                            bDisplay=False,
                            TxSystem=TxSystem,
                            **kargs)
                #now we combine the individual Nifti files into a single one , this is required mainly for proper visualization in Brainsight
                for fnames in [FilesSkull,FilesWater]:
                    nSub=[]
                    nRefocus=[]
                    for f in fnames:
                        fsub=f.replace('DataForSim.h5','FullElasticSolution_Sub_NORM.nii.gz')
                        nSub.append(nibabel.load(fsub))    
                        if kargs['bDoRefocusing']:
                            if 'Water_DataForSim.h5' in f:
                                fsubrefocus=fsub
                            else:
                                fsubrefocus=f.replace('DataForSim.h5','FullElasticSolutionRefocus_Sub_NORM.nii.gz')
                            nRefocus.append(nibabel.load(fsubrefocus))    
                    
                    for ss,sub in zip(['','Refocus'],[nSub,nRefocus]):
                        if len(sub)>0:
                            AllpData=np.zeros((len(sub),sub[0].shape[0],sub[0].shape[1],sub[0].shape[2]),dtype=np.float32)
                            for n,entry in enumerate(sub):
                                AllpData[n,:,:,:]=entry.get_fdata(dtype=np.float32)
                            AllpData=AllpData.max(axis=0)
                            combinedNifti=nibabel.Nifti1Image(AllpData,sub[0].affine,header=sub[0].header)
                            if 'Water_DataForSim.h5' in fnames[0] :
                                send = '_Water_FullElasticSolution_Sub_NORM.nii.gz'
                            else:
                                send = '_FullElasticSolution'+ss+'_Sub_NORM.nii.gz'
                            finalName=fnames[0].split('__Steer_X')[0]+send
                            save_nifti(combinedNifti,finalName)
                            _rec_artifact(finalName)

        if TxSystem in ['H317','TheraPhas','I12378','ATAC','R15148','R15646','R16081','IGT64_500','H301','DomeTx'] or geometry_type in ['flat_array_2D','focused_array','custom_3D']:
            kargs['bDryRun'] = True
            FilesWater=R.RunCases(targets=Target, 
                            bTightNarrowBeamDomain=True,
                            bForceRecalc=True,
                            bWaterOnly=True,
                            bDisplay=False,
                            TxSystem=TxSystem,
                            **kargs)
            outFiles={'FilesSkull':FilesSkull,'FilesWater':FilesWater}
            if bDryRun==False:
                queue.put(outFiles)
            else:
                return outFiles
    except BaseException as e:
        print('--Babel-Brain-Low-Error')
        print(traceback.format_exc())
        print(str(e))
