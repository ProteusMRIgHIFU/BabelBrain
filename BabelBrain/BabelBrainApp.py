# This Python file uses the following encoding: utf-8
'''
BabelBrain: Application for the planning and delivery of LIFU to be triggered from Brainsight
ABOUT:
    author        - Samuel Pichardo
    date          - July 16, 2022
    last update   - July 16, 2022
'''
import argparse
import logging
# logging.basicConfig(level=logging.INFO,
#                     format='%(name)s - %(levelname)s - %(asctime)s.%(msecs)03d - %(message)s',
#                     datefmt='%H:%M:%S')
import os
import platform
import re
import shutil
import sys
import time
from multiprocessing import Process, Queue
from pathlib import Path
import psutil
import cpuinfo

sys.path.append(os.path.abspath('../'))
sys.path.append(os.path.abspath('./'))

import SimpleITK as sitk
from FastGzip import write_sitk
import nibabel
import numpy as np
import importlib
import yaml
from PySide6.QtCore import QFile, QObject, QThread, Qt, Signal, Slot, QTimer
from Localization import TR
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPalette, QTextCursor, QMovie, QPixmap
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QLabel
)
from matplotlib import pyplot as plt
from matplotlib.pyplot import cm
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from matplotlib.backends.backend_qtagg import FigureCanvas, NavigationToolbar2QT
from matplotlib.figure import Figure
from GUIComponents.AppStyle import style_nav_toolbar
from nibabel import processing
from superqt import QLabeledDoubleRangeSlider

from BuildInfo import GetBuildLabel, TitleSuffix
from CalculateMaskProcess import CalculateMaskProcess
import MasterDomain
from CTZTEProcessing import ConfirmPseudoCT
from ConvMatTransform import (
    BSight_to_itk,
    ReadTrajectoryBrainsight,
    WriteTrajectoryBrainsight,
    GetBrainSightHeader,
    templateSlicer,
    read_itk_affine_transform,
    read_converted_itk_affine_transform,
    LocaliteTargeting
)
from SelFiles.SelFiles import SelFiles,ValidThermalProfile
import BrainsightSync
from BrainsightTrajectory import BrainsightTrajectory
from GUIComponents.custom_transducer_dialog import CUSTOM_TRANSDUCER_PREFIX

from Options.Options import AdvancedOptions, OptionalParams, ApplyAdvancedConfig
from ClockDialog import ClockDialog
from GUIComponents.nifti_viewer import NiftiViewerWindow

import Localization
from Utils.paths import resource_path
from Telemetry.Telemetry import send_telemetry
from datetime import datetime, timezone


# NOTE: this module is not the entry script. BabelBrain.py is: it calls
# multiprocessing.freeze_support() / set_start_method() and then main() below.
# Keeping the GUI out of the entry script stops every 'spawn' worker from
# importing it. Code that needs this module at run time (e.g. the server's
# persistent-session worker) imports it by name; see scripting._babel_main.


bINUSE_INSIDE_BRAINSIGHT = False




#from qtrangeslider import   QLabeledDoubleRangeSlider




_IS_MAC = platform.system() == 'Darwin'


def _TissueLegendNames():
    """Display names for the tissue-mask legend, translated at call time.

    The dict keys are stable internal identifiers and are never shown; only the
    values reach the user. Marking them up is what lets the TVUS overlay
    catalogue rename the cranial terms to their vertebral equivalents without a
    single mode test in the plotting code below.

    Must be called rather than cached at import time: the translators are
    installed in main(), after this module is imported.
    """
    return {
        'scalp':     TR("scalp"),
        'cort.':     TR("cort."),
        'trab.':     TR("trab."),
        'brain':     TR("brain"),
        'brain-n.s': TR("brain-n.s"),
        'white m.':  TR("white m."),
        'gray m.':   TR("gray m."),
        'CSF':       TR("CSF"),
        'Air':       TR("Air"),
    }

def get_text_values(initial_texts, parent=None, title="", label=""):
    '''
    Simple Input dialog to ask for multiple inputs
    '''
    dialog = QInputDialog()
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.show()
    # hide default QLineEdit
    dialog.findChild(QLineEdit).hide()

    editors = []
    for i, text in enumerate(initial_texts, start=1):
        editor = QLineEdit(text=text)
        dialog.layout().insertWidget(i, editor)
        editors.append(editor)

    ret = dialog.exec() == QDialog.Accepted
    return ret, [editor.text() for editor in editors]

###################################################################

ReturnCodes={}
ReturnCodes['SUCCES']=0
ReturnCodes['CANCEL_OR_INCOMPLETE']=1
ReturnCodes['ERROR_DOMAIN']=2
ReturnCodes['ERROR_ACOUSTICS']=3

##########################

class OutputWrapper(QObject):
    outputWritten = Signal(object, object)

    def __init__(self, parent, stdout=True):
        super().__init__(parent)
        if stdout:
            self._stream = sys.stdout
            sys.stdout = self
        else:
            self._stream = sys.stderr
            sys.stderr = self
        self._stdout = stdout

    def write(self, text):
        if bINUSE_INSIDE_BRAINSIGHT == False:
            self._stream.write(text)
        self.outputWritten.emit(text, self._stdout)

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

#Pointers to functions

GetSmallestSOS=None

_LastSelConfig=str(Path.home())+os.sep+os.path.join('.config','BabelBrain','lastselection.yaml')

_LocationInstallID = str(Path.home())+os.sep+os.path.join('.config','BabelBrain','installation.id')

_date_session = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

def GetLatestSelection():
    res=None
    if os.path.isfile(_LastSelConfig):
        with open(_LastSelConfig,'r') as f:
            try:
                res=yaml.safe_load(f)
            except BaseException as e:
                print('Unable to load previous selection')
                print(e)
                res=None
    return res

def SaveTelemetryLevelToConfig(level):
    '''
    Persist the telemetry level into the user's lastselection.yaml so the
    first-launch consent dialog is not shown again. Used before the BabelBrain
    main widget is constructed (which is what normally owns SaveLatestSelection).
    '''
    try:
        os.makedirs(os.path.split(_LastSelConfig)[0], exist_ok=True)
    except BaseException as e:
        print('Unable to save telemetry level')
        print(e)
        return
    cfg = GetLatestSelection() or {}
    cfg['TelemetryLevel'] = int(level)
    try:
        with open(_LastSelConfig, 'w') as f:
            yaml.safe_dump(cfg, f)
    except BaseException as e:
        print('Unable to save telemetry level')
        print(e)

def _styled_dialog_parent():
    """Return a stylesheet-carrying widget so QMessageBoxes raised from
    module-level helpers (no `self` in scope) still inherit the compact app
    font. The programmatic forms (MainForm, Tx panels) carry the stylesheet
    under objectName "Widget"; fall back to the active window itself."""
    app = QApplication.instance()
    win = app.activeWindow() if app else None
    if win is None:
        return None
    return win.findChild(QWidget, "Widget") or win


def GetInputFromBrainsight():
    '''
    Reads and validates input files exported from Brainsight for use in BabelBrain.

    Returns
    -------
    tuple
        res : dict or None
            Dictionary with paths and configuration if all files are valid, otherwise None.
        header : dict
            Header information from the Brainsight trajectory file.

    Raises
    ------
    SystemError
        If required input files are missing or invalid.
    '''
    res=None
    PathMat4Trajectory  = _BrainsightSyncPath + os.sep +'Input_Target.txt'
    PathT1W             = _BrainsightSyncPath + os.sep +'Input_Anatomical.txt'
    Pathsimbnibs_path   = _BrainsightSyncPath + os.sep +'Input_SegmentationsPath.txt'
    PathToSaveResults   = _BrainsightSyncPath + os.sep +'SimulationOutputPath.txt'


    if os.path.isfile(PathMat4Trajectory) and \
        os.path.isfile(PathT1W) and \
        os.path.isfile(Pathsimbnibs_path):
        res={}
        with open (PathT1W,'r') as f:
            l=f.readlines()[0].strip()
        res['T1W']=l

        res['outputfiles_path']=None

        if os.path.isfile(PathToSaveResults):
            with open (PathToSaveResults,'r') as f:
                l=f.readlines()[0].strip()
            if len(l)>0:
                res['outputfiles_path']=l   

        ID=ReadTrajectoryBrainsight(PathMat4Trajectory,bGetID=True)[1]
        if type(ID) is not list:
            ID=[ID] #we enforce a list of 1 ID to simpliy processing
        IdStr='+'.join(ID)

        header =  GetBrainSightHeader(PathMat4Trajectory)
        if header['Version']=='13':
            # EndWithError("Version 13 of export trajectory not supported.\nEnding BabelBrain execution")
            pass
        else:
            if header['Version'] not in ['14','15']:
                msgBox = QMessageBox(_styled_dialog_parent())
                msgBox.setIcon(QMessageBox.Warning)
                msgBox.setText(TR("Version of export trajectory not officially supported.\nBabelBrain will continue but issues may occur"))
                msgBox.exec()
            ValidateNiftiCoordinateSystem(header['Coordinate system'],res['T1W'])
                        

        if res['outputfiles_path'] is not None:
            outpath = res['outputfiles_path'] 
        else:
            outpath = os.path.dirname(res['T1W']) #+ os.sep + 'Babel' + os.sep + ID 
        
        
        #for the time being, we need the trajectory to be next to T1w
        RPath=outpath+os.sep+IdStr+'.txt'
        assert(shutil.copyfile(PathMat4Trajectory,RPath))

        print('ID,RPath',IdStr,RPath)

        res['Mat4Trajectory']=RPath
        
        with open (Pathsimbnibs_path,'r') as f:
            l=f.readlines()[0].strip()
        res['simbnibs_path']=l
        
         
        
        if not os.path.isdir(res['simbnibs_path']) or not os.path.isfile(res['T1W']) or not os.path.isfile(res['Mat4Trajectory']):
                print('Ignoring Brainsight config as files and dir may not exist anymore\n',res)
                res=None
    else:
        EndWithError("Incomplete Brainsight input files at\n" + BabelBrain._BrainsightSyncPath)

    ofiles =[_BrainsightSyncPath+ os.sep+'Output.txt',
            _BrainsightSyncPath+ os.sep+'Output_TargetModified.txt',
            _BrainsightSyncPath+ os.sep+'Output_Thermal.txt']
    for fpath in ofiles:
        if os.path.isfile(fpath):
            os.remove(fpath)
        
    return res,header

def ValidateNiftiCoordinateSystem(CoordinateSystem,T1W_fname):
    '''
    Validate that a Brainsight coordinate system (e.g. 'NIfTI:S:Aligned') agrees
    with the qform/sform codes of the T1W Nifti file; ends execution if not.
    '''
    if 'NIfTI' not in CoordinateSystem:
        EndWithError("BabelBrain only supports Nifti convention for trajectory")
    InputT1 = nibabel.load(T1W_fname)
    qformcode=int(InputT1.header['qform_code'])
    sformcode=int(InputT1.header['sform_code'])
    bValidT1W=False
    #we validate agreement between header of Brainsight trajectory and qform and sform codes in the Nifti file
    if CoordinateSystem == 'NIfTI:Q:Scanner':
        bValidT1W = qformcode==1
    elif CoordinateSystem == 'NIfTI:Q:Aligned':
        bValidT1W = qformcode==2
    elif CoordinateSystem == 'NIfTI:Q:MNI-152':
        bValidT1W = qformcode==3
    elif CoordinateSystem == 'NIfTI:Q:Talairach':
        bValidT1W = qformcode==4
    elif CoordinateSystem == 'NIfTI:Q:Other-Template':
        bValidT1W = qformcode==5
    elif CoordinateSystem == 'NIfTI:S:Scanner':
        bValidT1W = sformcode==1
    elif CoordinateSystem == 'NIfTI:S:Aligned':
        bValidT1W = sformcode==2
    elif CoordinateSystem == 'NIfTI:S:MNI-152':
        bValidT1W = sformcode==3
    elif CoordinateSystem == 'NIfTI:S:Talairach':
        bValidT1W = sformcode==4
    elif CoordinateSystem == 'NIfTI:S:Other-Template':
        bValidT1W = sformcode==5
    if not bValidT1W:
        EndWithError("Header coordinate system ("+CoordinateSystem +") does not match T1W Nifti header\n qformcode and sformcode [%i,%i]" %(qformcode,sformcode))

def GetInputFromBrainsightJSON():
    '''
    Reads and validates the JSON input exported by Brainsight 2.6 and newer
    (~/.BabelBrainSync/BabelBrainInput.json). Only called when that file exists.

    The file is first renamed to BabelBrainInput-read.json, so it is consumed
    once, even if invalid. The targets are written into a Brainsight trajectory
    text file next to the outputs, so the rest of BabelBrain (Step 1,
    ExportTrajectory, PlanTUS, ...) works as with the legacy text input. Target
    UUIDs are kept in the returned BrainsightInput object.

    Returns
    -------
    tuple
        res : dict
            Same entries as the dictionary returned by GetInputFromBrainsight.
        BrainsightIn : BrainsightSync.BrainsightInput
            Parsed JSON input (targets, UUIDs, coordinate system).
    '''
    ReadFName = BrainsightSync.ClaimInputJSON(_BrainsightSyncPath)
    try:
        BrainsightIn = BrainsightSync.ReadInputFile(ReadFName)
    except BrainsightSync.BrainsightSyncError as e:
        EndWithError("Invalid Brainsight input file\n" + ReadFName + "\n\n" + str(e))

    if not os.path.isdir(BrainsightIn.segmentation_path):
        EndWithError("Segmentation folder indicated by Brainsight does not exist:\n" + BrainsightIn.segmentation_path)
    if not os.path.isfile(BrainsightIn.anatomical_path):
        EndWithError("Anatomical file indicated by Brainsight does not exist:\n" + BrainsightIn.anatomical_path)

    ValidateNiftiCoordinateSystem(BrainsightIn.coordinate_system,BrainsightIn.anatomical_path)

    res={}
    res['T1W']=BrainsightIn.anatomical_path
    res['simbnibs_path']=BrainsightIn.segmentation_path
    res['outputfiles_path']=BrainsightIn.output_path
    if res['outputfiles_path'] is not None:
        outpath = res['outputfiles_path']
        os.makedirs(outpath,exist_ok=True)
    else:
        outpath = os.path.dirname(res['T1W'])

    IdStr='+'.join(BrainsightIn.names)
    RPath=outpath+os.sep+IdStr+'.txt'
    WriteTrajectoryBrainsight(RPath,
                              [t.mat4 for t in BrainsightIn.targets],
                              BrainsightIn.names,
                              BrainsightIn.coordinate_system,
                              CreatedBy=BrainsightIn.created_by)
    #we keep a copy of the input of this session next to the outputs
    shutil.copyfile(ReadFName,outpath+os.sep+IdStr+'_'+BrainsightSync.INPUT_JSON_READ)

    print('ID,RPath',IdStr,RPath)
    res['Mat4Trajectory']=RPath

    BrainsightSync.RemoveStaleOutputs(_BrainsightSyncPath)

    return res,BrainsightIn

def EndWithError(msg):
    '''
    Display an error message and raise a SystemError.

    Parameters
    ----------
    msg : str
        The error message to display.
    '''
    msgBox = QMessageBox(_styled_dialog_parent())
    msgBox.setIcon(QMessageBox.Critical)
    msgBox.setText(msg)
    msgBox.exec()
    raise SystemError(msg)

def save_T1W_iso(T1W_fname,T1WIso_fname,new_spacing=[1.0,1.0,1.0]):
    '''
    Resample a T1-weighted MRI image to isotropic voxel spacing and save to file.

    Parameters
    ----------
    T1W_fname : str
        Path to the input T1-weighted image.
    T1WIso_fname : str
        Path to save the isotropic resampled image.
    new_spacing : list of float, optional
        Desired voxel spacing (default is [1.0, 1.0, 1.0]).
    '''
    preT1=sitk.ReadImage(T1W_fname)
    getMin=sitk.MinimumMaximumImageFilter()
    getMin.Execute(preT1)
    minval=getMin.GetMinimum()
    original_spacing = preT1.GetSpacing()
    original_size = preT1.GetSize()
    new_size = [int(round(osz*ospc/nspc)) for osz,ospc,nspc in zip(original_size, original_spacing, new_spacing)]
    preT1=sitk.Resample(preT1, 
                    new_size, 
                    sitk.Transform(),
                    sitk.sitkNearestNeighbor,
                    preT1.GetOrigin(),
                    new_spacing,
                    preT1.GetDirection(), 
                    minval,
                    preT1.GetPixelID())
    write_sitk(preT1, T1WIso_fname)


_BrainsightSyncPath = str(Path.home()) + os.sep + '.BabelBrainSync'

######################

class BabelBrain(QWidget):
    '''
    Main TUS simulation application

    '''

    def __init__(self,widget,bInUseWithBrainsight=False,AltOutputFilesPath=None,BrainsightJSONInput=None,bTVUS_OPERATION=False):
        super(BabelBrain, self).__init__()
        #This file will store the last config selected

        self._AllTransducers = widget.GetAllTransducers()

        simbnibs_path=widget.ui.SimbNIBSlineEdit.text()
        T1W=widget.ui.T1WlineEdit.text()
        CT_or_ZTE_input=widget.ui.CTlineEdit.text()
        bUseCT=widget.ui.CTTypecomboBox.currentIndex()>0
        CTType=widget.ui.CTTypecomboBox.currentIndex()
        CTMapCombo = widget._dfCTParams.iloc[widget.ui.CTMappingcomboBox.currentIndex()].name
        Mat4Trajectory=widget.ui.TrajectorylineEdit.text()
        ThermalProfile=widget.ui.ThermalProfilelineEdit.text()
        last_custom_tx_yaml= widget.custom_transducer_config
        if widget.ui.SimbNIBSTypecomboBox.currentIndex()==0:
            SimbNIBSType ='charm'
        else:
            SimbNIBSType ='headreco'
        if widget.ui.TrajectoryTypecomboBox.currentIndex()==0:
            TrajectoryType ='brainsight'
        elif widget.ui.TrajectoryTypecomboBox.currentIndex()==1:
            TrajectoryType ='slicer'
        else:
            assert(widget.ui.TrajectoryTypecomboBox.currentIndex()==2)
            TrajectoryType ='localite'
        
        prevConfig = GetLatestSelection()
        if prevConfig is None:
            self.Config={}
        else:
            self.Config=prevConfig
        ComputingDevice,Backend =widget.GetSelectedComputingEngine()
        if ComputingDevice=='CPU':
            ComputingBackend=0
        elif Backend=='CUDA':
            ComputingBackend=1
        elif Backend=='OpenCL':
            ComputingBackend=2
        elif Backend=='Metal':
            ComputingBackend=3
        elif Backend=='MLX':
            ComputingBackend=4
        elif Backend=='Server':          # remote server offloads the GPU work
            ComputingBackend=5

        self.Config['bUseRayleighForWater']= True
        self.Config['ComputingBackend']=ComputingBackend
        self.Config['ComputingDevice']=ComputingDevice
        # Remote-server details when ComputingBackend==5 (else None); consumed by
        # the client/server offload path (RunServerCalculation).
        self.Config['RemoteServer']=widget.GetSelectedServer() if ComputingBackend==5 else None
        
        self.Config['is_custom_tx'] = widget.ui.TransducerTypecomboBox.currentData()['custom']
        self.Config['TxSystem']=widget.ui.TransducerTypecomboBox.currentData()['name']
        self.Config['TxModuleName']=widget.ui.TransducerTypecomboBox.currentData()['module_name']
        self.Config['TxType'] = widget.ui.TransducerTypecomboBox.currentData()['transducer_type']

        self.Config['simbnibs_path']=simbnibs_path
        self.Config['SimbNIBSType']=SimbNIBSType
        self.Config['TrajectoryType']=TrajectoryType
        self.Config['Mat4Trajectory']=Mat4Trajectory
        self.Config['OrigMat4Trajectory']=Mat4Trajectory
        self.Config['ThermalProfile']=ThermalProfile
        self.Config['last_custom_tx_yaml']=last_custom_tx_yaml
        self.Config['T1W']=T1W
        self.Config['bUseCT']=bUseCT
        self.Config['CTType']=CTType
        self.Config['CoregCT_MRI']=widget.ui.CoregCTcomboBox.currentIndex()
        self.Config['CT_or_ZTE_input']=CT_or_ZTE_input
        self.Config['CTMapCombo']=CTMapCombo
        ID=self.ReadTrajectory(bGetID=True)[1]
    
        if type(ID) is str:
            ID=[ID] #we enforce a list of 1 ID to simpliy processing

        self.Config['NumberTransducers']=len(ID)
        self.Config['ID'] = ID
        #filenames when saving results for Brainsight
        self.Config['bInUseWithBrainsight']= bInUseWithBrainsight #this will be use to sync input and output with Brainsight
        self.Config['BrainsightSyncPath']  = _BrainsightSyncPath
        self.Config['Brainsight-Output']   = _BrainsightSyncPath+ os.sep+'Output.txt'
        self.Config['Brainsight-OutputJSON']   = _BrainsightSyncPath+ os.sep+'Output.json'
        self.Config['Brainsight-Target']   = _BrainsightSyncPath+ os.sep+'Output_TargetModified.txt'
        self.Config['Brainsight-ThermalOutput']  = _BrainsightSyncPath+ os.sep+'Output_Thermal.txt'
        self.Config['Brainsight-ThermalOutputJSON'] = _BrainsightSyncPath+ os.sep+'Output_Thermal.json'

        if bInUseWithBrainsight:
            #if we are running from Brainsight
            for k in ['Brainsight-Output','Brainsight-OutputJSON','Brainsight-Target','Brainsight-ThermalOutput','Brainsight-ThermalOutputJSON']:
                fpath = self.Config[k]
                if os.path.isfile(fpath):
                    os.remove(fpath)
        if self.Config['NumberTransducers']==1:
            nEntries=1
        else:
            nEntries=self.Config['NumberTransducers']+1
        self._BrainsightOutput=['']*nEntries
        self._BrainsightThermalOutput=['']*nEntries

        if AltOutputFilesPath is not None:
            self.Config['OutputFilesPath']=AltOutputFilesPath
        else:
            self.Config['OutputFilesPath']=os.path.dirname(self.Config['T1W'])#+os.sep+'Babel'+os.sep+self.Config['ID']

        
        self.Config['T1WIso'] = self.Config['OutputFilesPath'] + os.sep + re.sub(r'\.nii(\.gz)?$', '', os.path.split(self.Config['T1W'])[1]) + '-isotropic.nii.gz'
        with open(os.path.join(resource_path(__file__),'version-gui.txt'), 'r') as f:
            self.Config['version'] =f.readlines()[0]
        # Which build this is, for non-stable builds only (empty otherwise).
        # Kept separate from ['version'] so anything parsing the version string
        # - including the Brainsight "Created by:" header, which has to stay a
        # bare approved version number - is unaffected.
        self.Config['BuildLabel'] = GetBuildLabel()

        #Brainsight 2.6+ communicates with JSON files; the only trigger is finding
        #BabelBrainInput.json, otherwise we use the legacy text files
        self.BrainsightSync=None
        if not bInUseWithBrainsight:
            self.Config['BrainsightProtocol']=None
        elif BrainsightJSONInput is None:
            self.Config['BrainsightProtocol']='legacy'
        else:
            self.Config['BrainsightProtocol']='json'
            self.Config['Brainsight-OutputJSONSync'] = _BrainsightSyncPath+ os.sep+BrainsightSync.OUTPUT_JSON
            if TrajectoryType=='brainsight' and [str(i) for i in ID]==BrainsightJSONInput.names:
                self.BrainsightSync=BrainsightSync.BrainsightJSONSync(BrainsightJSONInput,
                                                    self.Config['Brainsight-OutputJSONSync'],
                                                    'BabelBrain v'+self.Config['version'].strip())
            else:
                msgBox = QMessageBox(_styled_dialog_parent())
                msgBox.setIcon(QMessageBox.Warning)
                msgBox.setText("The selected trajectory is not the one provided by Brainsight.\n"
                               "Results will not be reported back to Brainsight.")
                msgBox.exec()

        self.Config['MultiPoint']=''
        self.Config['EnableMultiPoint']=False
        if widget.ui.MultiPointTypecomboBox.currentIndex()==1:
            self.Config['EnableMultiPoint']=True    
            self.Config['MultiPoint']=widget.ui.MultiPointlineEdit.text()

        self.Config['bTVUS_OPERATION']=bTVUS_OPERATION
            
        #default values for advanced features 

        # Fill any advanced-option keys missing from Config with their defaults
        # (force=False preserves a previously-loaded configuration). This is the
        # shared source of truth also used by scripting's reset_advanced_config.
        self._DefaultOptions=ApplyAdvancedConfig(self.Config,self._AllTransducers,force=False)
            
        self.Config['AdvancedParamsFile']=self.Config['OutputFilesPath']+os.sep+os.path.split(self.Config['T1W'])[1].split('.nii')[0]+'-AdvancedParams.yaml'
        self.SaveLatestSelection()

        self.load_ui()
        #in case of multipoint , we prepared 
        if len(self.Config['MultiPoint'].strip())>0 and\
            self.Config['EnableMultiPoint']:
            with open(self.Config['MultiPoint'],'r') as f:
                profile=yaml.safe_load(f)
            for n in range(len(profile['MultiPoint'])):
                #we convert to mm
                for k in ['X','Y','Z']:
                    profile['MultiPoint'][n][k]=profile['MultiPoint'][n][k] * 1e-3 #in mm
            self.AcSim.EnableMultiPoint(profile['MultiPoint'])
            self.ThermalSim.EnableMultiPoint()
        self.InitApplication()
        
        # Set default figure text color, works for both light and dark mode
        FIGTEXTCOLOR = np.array(self.palette().color(QPalette.WindowText).getRgb())/255.0
        plt.rcParams['text.color'] = FIGTEXTCOLOR
        plt.rcParams['axes.labelcolor'] = FIGTEXTCOLOR
        plt.rcParams['xtick.color'] = FIGTEXTCOLOR
        plt.rcParams['ytick.color'] = FIGTEXTCOLOR

        # Error text color for outputTerminal (red on both light and dark backgrounds)
        self._err_color = QColor(Qt.red)

        self._WorkingDialog = ClockDialog(self)
        self.moveTimer = QTimer(self)
        self.moveTimer.setSingleShot(True)
        self.moveTimer.timeout.connect(self.centerClockDialog)
        self.moveTimer.setInterval(500) 

        self.RETURN_CODE = ReturnCodes['CANCEL_OR_INCOMPLETE']

        self._TrackingTime={'Calculation time domain':0.0,
                            'Calculation time ultrasound':0.0,
                            'Calculation time thermal':0.0}
        self._NiftiCT = None
        self._NiftiAirMask = None

        self._bTrajAlreadyModified=False

        self._TelmetryMsgs=[]
        self._TimeStart = time.time()

        self.LogTelemetry('CTS:L1: BabelBrain started')
        self.LogTelemetry('CTS:L1: OS: '+ platform.platform())

        mem = psutil.virtual_memory()
        info = cpuinfo.get_cpu_info()
        print(f"CPU: {info['brand_raw']}")
        print(f'Total memory:{mem.total / 2**30:.2f} GB')
        self.LogTelemetry(f"CTS:L1: CPU: {info['brand_raw']}")
        self.LogTelemetry(f'CTS:L1: Memory: {mem.total / 2**30:.2f} GB')
        self.LogTelemetry(f'CTS:L1: GPU: {Backend} {ComputingDevice}')
        self.LogTelemetry(f"CTS:L4: Device: {self.Config['TxSystem']}")
        self.SendTelemetry()
        
        
    def showEvent(self, event):
        super().showEvent(event)
        self.centerOnScreen()

    def closeEvent(self, event):
        self.LogTelemetry('CTS:L1: BabelBrain closing')
        self.SendTelemetry(waittocomplete=True)
        if hasattr(self,'_vtk_visualization'):
            self._vtk_visualization.close()
        # Release any live remote session (server bb + temp workspace).
        if getattr(self,'_RemoteSession',None):
            try:
                from RunServerCalculation import cleanup_session
                cleanup_session(self)
            except Exception:
                pass
        super().closeEvent(event)  # let the default close logic run

    def centerOnScreen(self):
        # Get the screen geometry where the window is currently shown
        screen = self.screen().geometry()
        # Get the window geometry (including title bar, etc.)
        frame = self.frameGeometry()
        # Move the center of the frame to the screen center
        frame.moveCenter(screen.center())
        # Move the top-left point of the window to match
        self.move(frame.topLeft())
        
    def bHasTxWeights(self):
        '''
        Returns True if the current transducer has optimized weights
        '''
        return len(self.Config['TxOptimizedWeights'][self.Config['TxSystem']])>0
        
    def showClockDialog(self):
        self.centerClockDialog()
        # Show the dialog
        self._WorkingDialog.show()

    def hideClockDialog(self):
        self._WorkingDialog.hide()

    def centerClockDialog(self):
        # Calculate and set the new position for the dialog
        mainWindowCenter = self.geometry().center()
        self._WorkingDialog.move(
            mainWindowCenter.x() - 50,
            mainWindowCenter.y() - 50
        )

    def moveEvent(self, event):
        super().moveEvent(event)
        # Re-center the dialog when the main window moves
        if self._WorkingDialog.isVisible():
            self.moveTimer.start() # the timer will make the move of the wait dialog less clunky

    def SaveLatestSelection(self):
        # In server mode the configuration is memory-only: never persist to
        # lastselection.yaml (each client job carries its own config). Saving is
        # allowed only for a normal, local (non-server) session.
        if os.environ.get('BABEL_SERVER_MODE') == '1':
            return
        if not os.path.isfile(_LastSelConfig):
            try:
                os.makedirs(os.path.split(_LastSelConfig)[0],exist_ok=True)
            except BaseException as e:
                print('Unable to save selection')
                print(e)
                return
        if os.path.isdir(os.path.split(_LastSelConfig)[0]):
            with open(_LastSelConfig,'w') as f:
                try:
                    res=yaml.safe_dump(self.Config,f)
                except BaseException as e:
                    print('Unable to save selection')
                    print(e)

    def AddConfigInformation(self,key,entry):
        self.Config[key]=entry
        self.SaveLatestSelection()

    def load_ui(self):
        global GetSmallestSOS

        # Top-level form is now built programmatically — see MainForm.py.
        # Widget attribute names (tabWidget, IDLabel, CTZTETabs, USMask, …)
        # are preserved so the rest of this file references them unchanged.
        from MainForm import BabelBrainMainForm
        self.Widget = BabelBrainMainForm(self)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.addWidget(self.Widget)

        ## THIS WILL BE LOADED DYNAMICALLY in function of the active Tx
        import BabelDatasetPreps as DataPreps

        from TranscranialModeling.babel_integration.babel_integration_helpers import GetSmallestSOS
        idimport = self.Config['TxModuleName']
        ibsub=idimport
        try:
            if self.Config['is_custom_tx']:
                # Overridable: a job server points this at the client transducer
                # staged in the session's temp workspace (Utils.paths).
                from Utils.paths import custom_transducers_root
                module_directory = custom_transducers_root()
                sys.path.insert(0, str(module_directory))

                # Keeps transducers generated by older BabelBrain versions
                # importable; see Utils.custom_tx.
                from Utils.custom_tx import register_template_aliases
                register_template_aliases()

                WidgetAcSim = importlib.import_module(f"babel_{idimport}.babel_{ibsub}").__dict__[ibsub]
            else:
                WidgetAcSim = importlib.import_module(f"babel_transducers.{self.Config['TxType']}.{idimport}.babel_{idimport}").__dict__[ibsub]
        except ImportError as e:
            # Report what actually failed: a packaging gap and an unsupported
            # device both land here and are otherwise indistinguishable.
            logging.exception(e)
            EndWithError("TX system " + self.Config['TxSystem'] + " could not be loaded: " + str(e))

        from Babel_Thermal.Babel_Thermal import Babel_Thermal as WidgetThermal

        new_tab = WidgetAcSim(parent=self.Widget.tabWidget,MainApp=self)
        grid_tab = QGridLayout(new_tab)
        grid_tab.setSpacing(1)
        new_tab.setLayout(grid_tab)
        new_tab.tab_name_private = "AcSim"
        self.Widget.tabWidget.addTab(new_tab, TR("Step 2 - Ac Sim"))
        new_tab.setEnabled(False)
        self.AcSim=new_tab

        new_tab = WidgetThermal(parent=self.Widget.tabWidget,MainApp=self)
        grid_tab = QGridLayout(new_tab)
        grid_tab.setSpacing(1)
        new_tab.setLayout(grid_tab)
        new_tab.tab_name_private = "ThermalSim"
        self.Widget.tabWidget.addTab(new_tab, TR("Step 3 - Thermal Sim"))
        new_tab.setEnabled(False)
        self.ThermalSim=new_tab

        slider= QLabeledDoubleRangeSlider(Qt.Orientation.Horizontal)
        slider.setRange(0.05, 1.0)
        slider.setValue((0.1, 0.6))
        ZTE=self.Widget.CTZTETabs.widget(0)
        LayRange=ZTE.findChildren(QVBoxLayout)[0]
        # Insert before the layout's trailing stretch so the slider aligns to the
        # top of the tab (like the CT tab's HU threshold), not the bottom.
        LayRange.insertWidget(LayRange.count()-1, slider)
        self.Widget.ZTERangeSlider=slider
        # NB: do not call self.Widget.setStyleSheet() here — it would replace
        # (not extend) the compact _FORM_QSS applied in BabelBrainMainForm,
        # which already includes the QTabBar::tab::disabled rule.
        print("self.Config['CTType']",self.Config['CTType'])
        if self.Config['bUseCT'] == False:
            self.Widget.CTZTETabs.hide()
        elif self.Config['CTType'] not in [2,3]:
            self.Widget.CTZTETabs.setTabEnabled(0,False)
        if self.Config['CTType']==3: #PETRA, we change the label
            print('doing density selection')
            self.Widget.CTZTETabs.setTabText(0,TR("PETRA"))
            ZTE.findChild(QLabel,"RangeLabel").setText(TR("Normalized PETRA Range"))
        elif self.Config['CTType']==4: #Density, we change a little labels and limits
            self.Widget.CTZTETabs.setTabText(1,TR("Density"))
            self.Widget.CTZTETabs.widget(1).findChild(QLabel,"HULabel").setText(TR("Density threshold"))
            self.Widget.HUThresholdSpinBox.setMinimum(1050)
            self.Widget.HUThresholdSpinBox.setMaximum(3000)
            self.Widget.HUThresholdSpinBox.setValue(1200)
            
        self.Widget.HUTreshold=self.Widget.CTZTETabs.widget(1).findChildren(QDoubleSpinBox)[0]

        # self.Widget.TransparencyScrollBar.sliderReleased.connect(self.UpdateTransparency)
        self.Widget.TransparencyScrollBar.valueChanged.connect(self.UpdateTransparency)
        self.Widget.TransparencyScrollBar.setEnabled(False)
        self.Widget.HideMarkscheckBox.stateChanged.connect(self.HideMarks)

        if self.Config['TxSystem'] =='Single':
            USMaskkHzDropDown = self.Widget.USMaskkHzDropDown
            USMaskkHzDropDown.setEditable(True)
            USMaskkHzDropDown.lineEdit().textChanged.connect(self.StartManualMaskFrequency)
            USMaskkHzDropDown.lineEdit().editingFinished.connect(self.UpdateManualMaskFrequency)

        # Top-bar cue — only meaningful once AcSim exists, as the steering
        # flips are properties of the transducer class.
        self.UpdateOrientationCue()

    def UpdateOrientationCue(self):
        '''
        Refresh the top-bar glyph showing which way the device's +X / +Y
        steering axes point on screen (see _BabelBaseTx.FlipSteeringX/Y).
        '''
        if not hasattr(self,'AcSim'):
            return
        try:
            self.Widget.OrientationCue.SetOrientation(self.AcSim.FlipSteeringX,
                                                      self.AcSim.FlipSteeringY,
                                                      DeviceName=self.Config['TxSystem'])
        except BaseException as e:
            print('Unable to update orientation cue')
            print(e)


    @Slot()
    def StartManualMaskFrequency(self,txt):
        try:
            value = float(txt)
            if value <200 or value > 1000:
                self.Widget.CalculatePlanningMask.setEnabled(False)
            else:
                self.Widget.CalculatePlanningMask.setEnabled(True)
        except ValueError:
            self.Widget.CalculatePlanningMask.setEnabled(False)

    @Slot()
    def UpdateManualMaskFrequency(self):
        try:
            value = float(self.Widget.USMaskkHzDropDown.currentText())
            if value <200 or value > 1000:
                QMessageBox.warning(self, TR("Invalid Input"), TR("Please enter a valid frequency in kHz."))
                return
            self.UpdateMaskParameters()
            self.Widget.CalculatePlanningMask.setEnabled(True)
        except ValueError:
            QMessageBox.warning(self, TR("Invalid Input"), TR("Please enter a valid frequency in kHz."))
            self.Widget.USMaskkHzDropDown.setFocus()

    @Slot()
    def handleOutput(self, text, stdout):
        color = self.palette().color(QPalette.WindowText)
        self.Widget.outputTerminal.moveCursor(QTextCursor.End)
        self.Widget.outputTerminal.setTextColor(color if stdout else self._err_color)
        self.Widget.outputTerminal.insertPlainText(text)
        self.Widget.outputTerminal.setTextColor(color)

    def InitApplication(self):
        '''
        Initialization of GUI controls using configuration information

        '''
     
        while self.Widget.USMaskkHzDropDown.count()>0:
            self.Widget.USMaskkHzDropDown.removeItem(0)

        for f in self.AcSim.Config['USFrequencies']:
            self.Widget.USMaskkHzDropDown.insertItem(0, '%i'%(f/1e3))

        if self.Config['TxSystem']=='Single': #for the single Tx , we use 500 kHz as default
            sel=self.Widget.USMaskkHzDropDown.findText('500')
            self.Widget.USMaskkHzDropDown.setCurrentIndex(sel)

        self.UpdateWindowTitle()

        #we connect callbacks
        self.Widget.CalculatePlanningMask.clicked.connect(self.GenerateMask)

        self.Widget.USMaskkHzDropDown.currentIndexChanged.connect(self.UpdateFrequencyFloat)
        self.Widget.USPPWSpinBox.valueChanged.connect(self.UpdateParamsMaskFloat)

        if self.AcSim.Config['USFrequencies'][0]<=350e3: #we set default to 9 PPW for low frequencies
            self.Widget.USPPWSpinBox.setValue(9)
        
        self.Widget.AdvancedOptions.clicked.connect(self.ShowAdvancedOptions)

        #Then we update the GUI and control parameters
        self.UpdateFrequencyFloat(0)
        self.UpdateMaskParameters()

        # In server mode there is no GUI terminal to mirror to, and widgets are
        # created/destroyed per job — hijacking sys.stdout would leave it
        # dangling on a deleted QObject (RuntimeError on the next print). Keep the
        # real stdout for the server console/log.
        if os.environ.get('BABEL_SERVER_MODE') != '1':
            stdout = OutputWrapper(self, True)
            stdout.outputWritten.connect(self.handleOutput)
#        stderr = OutputWrapper(self, False)
#        stderr.outputWritten.connect(self.handleOutput)

        self.Widget.vtkVisualizationqPushButton.clicked.connect(self.OpenVTKVisualization)
        self.Widget.vtkVisualizationqPushButton.setEnabled(False)

    def UpdateWindowTitle(self):
        IDTitle='+'.join(self.Config['ID'])
        # Same annotation as the file-selection dialog; empty for source runs
        # and stable releases, where the plain version number is the signal.
        BuildTitle=TitleSuffix(self.Config.get('BuildLabel',''))
        if self.Config['bTVUS_OPERATION']:
            root_title = 'BabelBrain-TVUS mode'
        else:
            root_title='BabelBrain'
        self.setWindowTitle(root_title+' V'+
                            self.Config['version'].rstrip() + BuildTitle +' - ' + 
                            IDTitle + ' - ' + 
                            self.Config['TxSystem'] + ' - ' + 
                            os.path.split(self.Config['ThermalProfile'])[1].split('.yaml')[0])
        self.Widget.IDLabel.setText(IDTitle)
        self.Widget.TXLabel.setText(self.Config['TxSystem'])
        self.Widget.ThermalProfileLabel.setText(os.path.split(self.Config['ThermalProfile'])[1].split('.yaml')[0])
    
    def UpdateThermalProfile(self,fThermalProfile):
        bValid,msg = ValidThermalProfile(fThermalProfile)
        if not bValid:
            print('bValid,msg',bValid,msg)
            msgBox = QMessageBox(self.Widget)
            msgBox.setText(TR("Please indicate valid entries in the profile"))
            msgBox.setDetailedText(msg)
            msgBox.exec()
            return False
        else:
            self.Config['ThermalProfile']=fThermalProfile
            self.UpdateWindowTitle()
            self.SaveLatestSelection()
            return True

    def UpdateMaskParameters(self):
        '''
        Update of GUI elements and parameters to be used in TUS
        '''
        self.Widget.USMaskkHzDropDown.setProperty('UserData',float(self.Widget.USMaskkHzDropDown.currentText())*1e3)

        for obj in [self.Widget.USPPWSpinBox]:
            obj.setProperty('UserData',obj.value())

        if self.Config['TxSystem']=='DomeTx':
            #for the DomeTx we have only some limited PPW
            if float(self.Widget.USMaskkHzDropDown.currentText())!=220:
                self.Widget.USPPWSpinBox.setValue(6)
                self.Widget.USPPWSpinBox.setMinimum(6)
                self.Widget.USPPWSpinBox.setMaximum(6)
            else:
                self.Widget.USPPWSpinBox.setMinimum(6)
                self.Widget.USPPWSpinBox.setMaximum(12)
                self.Widget.USPPWSpinBox.setValue(9)

    @Slot()
    def ShowAdvancedOptions(self):
        
        options = AdvancedOptions(self.Config,
                                 self.AcSim.Config,
                                 self._DefaultOptions,
                                 self._AllTransducers,
                                 parent=self)
        ret=options.exec()
        if hasattr(options,'NewValues'):
            for k in options.NewValues.keys():
                self.Config[k]=getattr(options.NewValues,k)
            self.SaveLatestSelection()

    @Slot(float)
    def UpdateFrequencyFloat(self, newvalue):
        if float(self.Widget.USMaskkHzDropDown.currentText())>350:
            self.Widget.USPPWSpinBox.setValue(6)
        else:
            self.Widget.USPPWSpinBox.setValue(9)
        self.UpdateMaskParameters()

    @Slot(float)
    def UpdateParamsMaskFloat(self, newvalue):
        self.UpdateMaskParameters()


    @Slot()
    def GenerateMask(self):
        '''
        This function will produce the mask required for simulation
        '''
        Frequency=  self.Widget.USMaskkHzDropDown.property('UserData')
        BasePPW=self.Widget.USPPWSpinBox.property('UserData')
        self._Frequency =Frequency
        self._BasePPW =BasePPW

    
        #we prepare paths
        self._prefix=[ p + '_' + self.Config['TxSystem'] +'_%ikHz_%iPPW_' %(int(Frequency/1e3),BasePPW) for p in self.Config['ID']]
        self._merged_prefix = '+'.join(self.Config['ID']) +'_'+ self.Config['TxSystem'] +'_%ikHz_%iPPW_' %(int(Frequency/1e3),BasePPW)
        self._prefix_path=[self.Config['OutputFilesPath']+os.sep+p for p in self._prefix]
        self._merged_prefix_path = self.Config['OutputFilesPath']+os.sep+self._merged_prefix
        self._outnameMask=[p+'BabelViscoInput.nii.gz' for p in self._prefix_path]
        self._T1W_resampled_fname=[p.split('BabelViscoInput.nii.gz')[0]+'T1W_Resampled.nii.gz' for p in self._outnameMask]
        
        self._MaskNib =[None]*len(self.Config['ID'])
        self._T1WNib  =[None]*len(self.Config['ID'])
        self._NiftiCT =[None]*len(self.Config['ID'])
        self._NiftiAirMask =[None]*len(self.Config['ID'])
        self.FinalMaskRaw =[None]*len(self.Config['ID'])
        self._FinalMask =[None]*len(self.Config['ID'])
        self._T1WDataRaw =[None]*len(self.Config['ID'])
        self._NiftiSkull =[None]*len(self.Config['ID'])
        self._NiftiWater =[None]*len(self.Config['ID'])
        self._NiftiIntensity =[None]*len(self.Config['ID'])
        self._NiftiTemperature =[None]*len(self.Config['ID'])

        combinedID='+'.join(self.Config['ID'])
        self._trackingtimefile = self.Config['OutputFilesPath']+os.sep+combinedID+'_%ikHz_%iPPW_' %(int(Frequency/1e3),BasePPW)+'ExecutionTimes.yml'

        self._TrajectoryNumber=0
        #we run first trajectory, most cases it will be only one
        self.ExecuteTrajectory()

    def IsRemoteBackend(self):
        """True when the selected computing engine is a remote server (offload)."""
        return self.Config.get('ComputingBackend')==5

    def _NotifyRemoteNotWired(self):
        srv=(self.Config.get('RemoteServer') or {}).get('name','the remote server')
        msgBox = QMessageBox(self.Widget)
        msgBox.setIcon(QMessageBox.Information)
        msgBox.setText(TR("Remote execution on '%s' is being set up and is not available "
                       "yet in this build.\n\nSelect a local GPU in the computing-engine "
                       "dropdown to run now.") % srv)
        msgBox.exec()

    def _NotifyRemoteMultiTrajUnsupported(self):
        msgBox = QMessageBox(self.Widget)
        msgBox.setIcon(QMessageBox.Information)
        msgBox.setText(TR("Remote execution currently supports a single trajectory.\n\n"
                       "Use a single-trajectory input for remote offload, or select a "
                       "local GPU for multi-trajectory runs."))
        msgBox.exec()

    def ExecuteTrajectory(self):

        basedir = self.Config['OutputFilesPath']
        if not os.path.isdir(basedir):
            try:
                os.makedirs(basedir)
            except:
                msgBox = QMessageBox(self.Widget)
                msgBox.setIcon(QMessageBox.Critical)
                msgBox.setText(TR("Unable to create directory to save results at:\n") + basedir)
                msgBox.exec()
                raise

        if not os.path.isfile(self._trackingtimefile):
            self.UpdateComputationalTime('domain',0.0) #this will initalize the trackig file

        print('outname',self._outnameMask[self._TrajectoryNumber])
        bCalcMask=False
        if self.IsRemoteBackend():
            # Remote Step 1 runs ALL trajectories in a single server job. Only the
            # first trajectory triggers the server run; once it finishes it has
            # downloaded every trajectory's mask, so the chained trajectories just
            # reload from disk (bCalcMask stays False). _bRemotePlanningComplete
            # is set True by VerifyResults (recalc) or here (reload).
            if self._TrajectoryNumber == 0:
                self._bRemotePlanningComplete = False
                if os.path.isfile(self._outnameMask[0]) and os.path.isfile(self._T1W_resampled_fname[0]):
                    ret = QMessageBox.question(self.Widget,'', TR("Mask file already exists.\nDo you want to recalculate?\nSelect No to reload"), QMessageBox.Yes | QMessageBox.No)
                    bCalcMask = (ret == QMessageBox.Yes)
                else:
                    bCalcMask = True
                if not bCalcMask:
                    self._bRemotePlanningComplete = True
            else:
                bCalcMask = False       # chained trajectory: reload downloaded files
        elif os.path.isfile(self._outnameMask[self._TrajectoryNumber]) and os.path.isfile(self._T1W_resampled_fname[self._TrajectoryNumber]):
            if self._ExistingMaskTrajectoryChanged():
                # same trajectory ID, different matrix (e.g. refined and re-exported):
                # the existing mask is stale, so it is recalculated without asking
                print('Trajectory',self.Config['ID'][self._TrajectoryNumber],
                      'changed since its mask was calculated, recalculating')
                bCalcMask=True
            else:
                # Parent to self.Widget (the styled MainForm) so the dialog inherits
                # the compact _FORM_QSS; self is the top-level app and carries no
                # stylesheet of its own.
                ret = QMessageBox.question(self.Widget,'', TR("Mask file already exists.\nDo you want to recalculate?\nSelect No to reload"), QMessageBox.Yes | QMessageBox.No)

                if ret == QMessageBox.Yes:
                    bCalcMask=True
        else:
            bCalcMask = True

        if bCalcMask:
            #We run the Background
            # Reset the chaining flag; VerifyResults sets it True only on a
            # successful run that should be followed by another trajectory.
            self._bRunNextTrajectory = False
            self.thread = QThread()
            if self.IsRemoteBackend():
                # Offload Step 1 to the configured remote server. The worker
                # mirrors RunMaskGeneration's signals, so the wiring below is
                # identical for local and remote runs.
                from RunServerCalculation import RunServerCalculation, STEP_PLANNING
                self.worker = RunServerCalculation(self, STEP_PLANNING)
            else:
                self.worker = RunMaskGeneration(self)
            self.worker.moveToThread(self.thread)
            self.thread.started.connect(self.worker.run)
            self.worker.finished.connect(self.VerifyResults)
            self.worker.finished.connect(self.SendTelemetry)
            self.worker.finished.connect(self.thread.quit)
            self.worker.finished.connect(self.worker.deleteLater)
            self.thread.finished.connect(self.thread.deleteLater)
            # Chain the next trajectory only once the thread's event loop has
            # actually exited (thread.finished), never from worker.finished —
            # at that earlier point thread.quit() is still queued and the
            # thread is alive, so starting a new run would deadlock/crash.
            self.thread.finished.connect(self._StartNextTrajectory)


            self.worker.endError.connect(self.NotifyError)
            self.worker.endError.connect(self.SendTelemetry)
            self.worker.endError.connect(self.thread.quit)
            self.worker.endError.connect(self.worker.deleteLater)

            self.worker.logTelemetry.connect(self.LogTelemetry)

            self.thread.start()
            self.Widget.tabWidget.setEnabled(False)
            self.showClockDialog()

        else:
            self.UpdateMask()
            # Reload path: no worker thread is spawned, so advance to the next
            # trajectory directly.
            if self._TrajectoryNumber<len(self.Config['ID'])-1:
                self._TrajectoryNumber+=1
                self.ExecuteTrajectory()

    def _ExistingMaskTrajectoryChanged(self):
        '''
        True when the existing Step 1 output of the current trajectory was calculated with a
        different trajectory matrix than the one now in the trajectory file. Outputs without a
        trajectory record (older releases, legacy Step 1) are not considered changed.
        '''
        try:
            RMat=MasterDomain.SelectTrajectory(self.ReadTrajectory(),self._TrajectoryNumber)
        except Exception as e:
            print('Unable to read trajectory to compare with existing mask:',e)
            return False
        return MasterDomain.TrajectoryMatchesRecord(self._outnameMask[self._TrajectoryNumber],RMat) is False

    def ReadTrajectory(self,bGetID=False,sel_fname=''):
        if len(sel_fname)>0:
            if not os.path.isfile(sel_fname):
                raise ValueError(f'sel_fname should point to a valid file: {sel_fname}')
            input_fname = sel_fname
        else:
            input_fname = self.Config['Mat4Trajectory']
             
        if self.Config['TrajectoryType']=='brainsight':
            return ReadTrajectoryBrainsight(input_fname,bGetID=bGetID)
        elif self.Config['TrajectoryType']=='slicer':
            return read_converted_itk_affine_transform(input_fname,bGetID=bGetID)
        elif self.Config['TrajectoryType']=='localite':
            return LocaliteTargeting.from_file(input_fname).ReturnBabelBrainTrajectories(bGetID=bGetID)
        else:
            raise ValueError("trajectory type not supported yet: "+self.Config['TrajectoryType'])
         

    #this will modify the coordinates of the trajectory
    def ExportTrajectory(self,CorR=0.0,CorA=0.0,CorS=0.0,Ntraj=0):

        MultiYaml=None
        if self.Config['TrajectoryType']=='brainsight' or\
            os.path.splitext(self.Config['Mat4Trajectory'])[1].lower() in ['.txt','.xml']:
            prevName=self.Config['Mat4Trajectory']
        else:
            with open(self.Config['Mat4Trajectory']) as f:
                multi=yaml.safe_load(f)
            prevName=multi[self.Config['ID'][Ntraj]]
            MultiYaml = os.path.join(self.Config['OutputFilesPath'],'_mod_'+os.path.split(self.Config['Mat4Trajectory'])[1])
        newFName=os.path.join(self.Config['OutputFilesPath'],'_mod_'+os.path.split(prevName)[1])
        # with a multi-trajectory yaml (slicer), this trajectory's file may not exist yet and throw an error
        bUseModified=self._bTrajAlreadyModified and os.path.isfile(newFName)

        if bUseModified:
            OrigTraj=self.ReadTrajectory(sel_fname=newFName)
        else:
            OrigTraj=self.ReadTrajectory()
        if len(OrigTraj.shape)==3:
            OrigTraj=OrigTraj[:,:,Ntraj]
        OrigTraj[0,3]-=CorR
        OrigTraj[1,3]-=CorA
        OrigTraj[2,3]-=CorS
                
        if self.Config['TrajectoryType']=='brainsight':
            if bUseModified:
                BTraj=BrainsightTrajectory.from_file(newFName)
            else:
                BTraj=BrainsightTrajectory.from_file(self.Config['Mat4Trajectory'])
            BTraj.set_metadata('Created by','BabelBrain ' + self.Config['version'].strip())
            BTraj.set_location(Ntraj,OrigTraj[:3,3])
            name=BTraj.get_name(Ntraj)
            if not name.startswith('_mod_'):
                BTraj.rename(Ntraj,'_mod_'+name)
            BTraj.to_file(newFName)
        elif self.Config['TrajectoryType']=='slicer':
            transform = BSight_to_itk(OrigTraj)
            transform[:3,:3]=transform[:3,:3].T
            outString=templateSlicer.format(m0n0=transform[0,0],
                                        m0n1=transform[1,0],
                                        m0n2=transform[2,0],
                                        m1n0=transform[0,1],
                                        m1n1=transform[1,1],
                                        m1n2=transform[2,1],
                                        m2n0=transform[0,2],
                                        m2n1=transform[1,2],
                                        m2n2=transform[2,2],
                                        X=transform[0,3],
                                        Y=transform[1,3],
                                        Z=transform[2,3])
        
            with open(newFName,'w') as f:
                f.write(outString)
            if MultiYaml is not None:
                # keep entries of trajectories already exported
                with open(MultiYaml) as f:
                    multi=yaml.safe_load(f)
                multi[self.Config['ID'][Ntraj]]=newFName
                with open(MultiYaml,'w') as f:
                    yaml.dump(multi,f)
        else:

            #For Localite, we need a different approach
            #We calculate the difference in in the initial mechanical corrections and the current one
            #then we calculate that difference to 
            AcWidget=self.AcSim._Widgets[Ntraj]
            if bUseModified:
                LocTraj=LocaliteTargeting.from_file(newFName)
            else:
                LocTraj=LocaliteTargeting.from_file(self.Config['Mat4Trajectory'])
            
            InitTraj=LocaliteTargeting.from_file(self.Config['Mat4Trajectory'])
            prevSteering=InitTraj[Ntraj].steering
            InitCorrecX=0.0
            InitCorrecY=0.0
            InitCorrecZ=0.0

            CurrentMechanicalX=0.0
            CurrentMechanicalY=0.0
            CurrentMechanicalZ=0.0
                        

            if self.Config['TxType'] in ['flat_array_2D','focused_array']:
                InitCorrecX=np.round(prevSteering[2],1) #we emulate the rounding in the controls
                InitCorrecY=np.round(prevSteering[1],1)
                if self.Config['TxType'] == 'flat_array_2D':
                    InitCorrecZ=np.round(prevSteering[0]-AcWidget.DistanceSkinLabel.property('UserData'),1)
                else:
                    InitCorrecZ=np.round(AcWidget.DistanceSkinLabel.property('UserData')-prevSteering[0],1)
            
            CurrentMechanicalX=AcWidget.XMechanicSpinBox.value()
            CurrentMechanicalY=AcWidget.YMechanicSpinBox.value()

            if hasattr(AcWidget,'DistanceConeToFocusSpinBox'):
                CurrentMechanicalZ=AcWidget.DistanceSkinLabel.property('UserData')-AcWidget.DistanceConeToFocusSpinBox.value()
            elif  hasattr(AcWidget,'SkinDistanceSpinBox'):
                CurrentMechanicalZ=AcWidget.SkinDistanceSpinBox.value()
    
            FocIJK=np.ones((4,1))
            FocIJK[:3,0]=np.array(np.where(self._FinalMask[Ntraj]==5)).flatten()
            
            FocIJKInit=FocIJK.copy()
            #we adjust in steps
            FocIJKInit[0,0]+=InitCorrecX/self._MaskNib[0].header.get_zooms()[0]
            FocIJKInit[1,0]+=InitCorrecY/self._MaskNib[0].header.get_zooms()[1]
            FocIJKInit[2,0]+=InitCorrecZ/self._MaskNib[0].header.get_zooms()[2]

            FocRASInit=self._MaskNib[Ntraj].affine@FocIJKInit

            FocIJKAdjust=FocIJK.copy()
            #we adjust in steps
            FocIJKAdjust[0,0]+=CurrentMechanicalX/self._MaskNib[Ntraj].header.get_zooms()[0]
            FocIJKAdjust[1,0]+=CurrentMechanicalY/self._MaskNib[Ntraj].header.get_zooms()[1]
            FocIJKAdjust[2,0]+=CurrentMechanicalZ/self._MaskNib[Ntraj].header.get_zooms()[2]
            
            FocRASAdjust=self._MaskNib[Ntraj].affine@FocIJKAdjust

            FocRASAdjust-=FocRASInit

            #The difference in RAS is converted to the Localite convention and added to the pose translation vector
            #first we copy the pose matrix to avoid accumulating changes
            LocTraj[Ntraj].pose=InitTraj[Ntraj].pose
            LocTraj[Ntraj].update_localite_pose(FocRASAdjust[0],FocRASAdjust[1],FocRASAdjust[2])

            if hasattr(AcWidget,'ZSteeringSpinBox'):
                LocTraj[Ntraj].steering[0]=AcWidget.ZSteeringSpinBox.value()
            elif  hasattr(AcWidget,'TPODistanceSpinBox'):
                LocTraj[Ntraj].steering[0]=AcWidget.TPODistanceSpinBox.value()
            if hasattr(AcWidget,'YSteeringSpinBox'):
                LocTraj[Ntraj].steering[1]=-AcWidget.YSteeringSpinBox.value()
            if hasattr(AcWidget,'XSteeringSpinBox'):
                LocTraj[Ntraj].steering[2]=-AcWidget.XSteeringSpinBox.value()
            LocTraj.to_file(newFName)
        self._bTrajAlreadyModified=True
        return newFName

    def NotifyBrainsightTrajectoryReplaced(self,Ntraj,Mat4):
        '''
        Notify the Brainsight sync (JSON scheme only) that trajectory Ntraj was
        replaced (e.g. by PlanTUS), keeping its UUID. Results previously
        reported for it, and the merged results, are withdrawn; the new pose
        is reported with the results once Steps 1 and 2 are executed again.
        '''
        if self.Config.get('BrainsightProtocol')!='json' or self.BrainsightSync is None:
            return
        self._BrainsightOutput[Ntraj]=''
        self._BrainsightThermalOutput[Ntraj]=''
        if len(self._BrainsightOutput)>1:
            self._BrainsightOutput[-1]=''
            self._BrainsightThermalOutput[-1]=''
        self.BrainsightSync.ReplaceTrajectory(Ntraj,Mat4)

    def ClearThermalOutputs(self,Ntraj=None):
        '''Withdraw stale Step-3 results of Ntraj (if any) and the merged ones, incl. from VTK and Brainsight.'''
        lTraj=[] if Ntraj is None else [Ntraj]
        for n in lTraj:
            self._NiftiIntensity[n]=None
            self._NiftiTemperature[n]=None
            self._BrainsightThermalOutput[n]=''
        for a in ['_NiftiMergedIntensity','_NiftiMergedTemperature']:
            if hasattr(self,a):
                delattr(self,a)
        if len(self._BrainsightThermalOutput)>1:
            self._BrainsightThermalOutput[-1]=''

        if hasattr(self,'_vtk_visualization'):
            for n,viewer in enumerate(self._vtk_visualization.viewer):
                lid=['MergedTemperature','MergedIntensity']
                if n in lTraj:
                    lid+=['Intensity','Temperature']
                for id in lid:
                    nrow,row=self._FindViewerRow(viewer,id)
                    if nrow>=0:
                        viewer._on_remove_requested(nrow)
        self.ThermalSim.UpdateBSightThermalOutputs()

    def ClearMergedAcResults(self):
        '''Withdraw the stale combined Step-2 field, incl. from VTK and Brainsight.'''
        if hasattr(self,'_NiftiMergeAc'):
            delattr(self,'_NiftiMergeAc')
        if hasattr(self,'_vtk_visualization'):
            for viewer in self._vtk_visualization.viewer:
                nrow,row=self._FindViewerRow(viewer,'MergedAc')
                if nrow>=0:
                    viewer._on_remove_requested(nrow)
        if len(self._BrainsightOutput)>1 and self._BrainsightOutput[-1]!='':
            self._BrainsightOutput[-1]=''
            self.AcSim.UpdateBSightOutputs()
        self.ThermalSim.UpdateCombineResultsButton()

    def MergedAcResultsAvailable(self):
        return hasattr(self,'_NiftiMergeAc')

    def UpdateAcousticTab(self):
        self.AcSim._txTabs.setCurrentIndex(self._TrajectoryNumber)
        self.AcSim.NotifyGeneratedMask()
        #once UI elements are updated, we handle here special cases
        if self.Config['TrajectoryType']=='localite':
            LocTraj = LocaliteTargeting.from_file(self.Config['Mat4Trajectory'])
            Steering=LocTraj[self._TrajectoryNumber].steering
            AcWidget=self.AcSim._Widgets[self._TrajectoryNumber]
            if self.Config['TxType'] in ['focused_array','flat_array_2D']:
                AcWidget.XSteeringSpinBox.setValue(-Steering[2])
                AcWidget.YSteeringSpinBox.setValue(-Steering[1])
                AcWidget.XMechanicSpinBox.setValue(Steering[2])
                AcWidget.YMechanicSpinBox.setValue(Steering[1])
            if self.Config['TxType'] in ['focused_array','flat_array_2D','focused_annular_array']:
                if self.Config['TxType'] == 'focused_annular_array':
                    AcWidget.TPODistanceSpinBox.setValue(Steering[0]) #TODO: Need to verify with Localite if for CTX type devices this is relative to the natural focus or the outplane - for the time being, we are assuming it is relative to the out plane
                else:
                    AcWidget.ZSteeringSpinBox.setValue(Steering[0]) #TODO: Need to verify with Localite if for focused array this is relative to the natural focus or the outplane - for the time being, we are assuming it is relative to the natural focus 
                if hasattr(AcWidget,'SkinDistanceSpinBox'):
                    AcWidget.SkinDistanceSpinBox.setValue(Steering[0]-AcWidget.DistanceSkinLabel.property('UserData'))
                elif hasattr(AcWidget,'DistanceConeToFocusSpinBox'):
                    AcWidget.DistanceConeToFocusSpinBox.setValue(self.AcSim.CalculateDistanceFromSkin()-Steering[0])
            if self.Config['TxSystem'] == 'TheraPhas':
                AcWidget.RefocusingcheckBox.setChecked(True)


    def NotifyError(self):
        self.SetErrorDomainCode()
        self.hideClockDialog()
        if 'BABEL_PYTEST' not in os.environ:
            msgBox = QMessageBox(self.Widget)
            msgBox.setIcon(QMessageBox.Critical)
            msgBox.setText(TR("There was an error in execution -\nconsult log window for details"))
            msgBox.exec()
        else:
            #this will unblock for PyTest
            self.testing_error = True
            self.Widget.tabWidget.setEnabled(True)

    def VerifyResults(self,output_files):
        self.hideClockDialog()
        # Remote Step 1 computed every trajectory in one server job and downloaded
        # them all; mark it so the chained trajectories reload instead of re-running.
        if self.IsRemoteBackend():
            self._bRemotePlanningComplete = True
        if self.Config['bUseCT']:
            if self.Config['CTType'] in [2,3]:
                if not ConfirmPseudoCT(output_files['pCTfname']):
                    self.UpdateMask(bDeleteOnly=True)
                    return
        self.UpdateMask()
        # Only flag that the next trajectory should run; the actual launch is
        # deferred to _StartNextTrajectory, fired by thread.finished once the
        # current worker thread has fully stopped.
        if self._TrajectoryNumber<len(self.Config['ID'])-1:
            self._bRunNextTrajectory = True

    def _StartNextTrajectory(self):
        '''
        Invoked from thread.finished (current worker thread fully stopped).
        Carries over to the next trajectory if VerifyResults flagged one.
        '''
        if getattr(self,'_bRunNextTrajectory',False):
            self._bRunNextTrajectory = False
            self._TrajectoryNumber += 1
            self.ExecuteTrajectory()

    def _ensurePlanningTabs(self):
        '''
        Build (or rebuild) the per-trajectory tab container inside USMask.

        One tab is created per entry in self.Config['ID'], using the ID as the
        tab title. Each tab owns its own matplotlib figure/canvas; the artists
        and per-trajectory state are stored in self._trajPanels[i]. With a single
        trajectory (the common case) the tab bar and pane frame are hidden so the
        view matches the original single-panel look.
        '''
        IDs = list(self.Config['ID'])
        if not hasattr(self,'_planningTabs'):
            outer = QVBoxLayout(self.Widget.USMask)
            outer.setContentsMargins(0, 0, 0, 0)
            self._planningTabs = QTabWidget(self.Widget.USMask)
            # Keep trajectory names fully visible: never elide the labels, and
            # let the bar scroll (rather than squeeze tabs into "...") when many
            # trajectories don't fit the available width.
            tab_bar = self._planningTabs.tabBar()
            tab_bar.setElideMode(Qt.ElideNone)
            tab_bar.setExpanding(False)
            self._planningTabs.setUsesScrollButtons(True)
            outer.addWidget(self._planningTabs)
            self._trajPanels = []
            self._trajPanelIDs = None

        if self._trajPanelIDs != IDs:
            # Trajectory set changed — discard old tabs and rebuild from scratch.
            while self._planningTabs.count():
                w = self._planningTabs.widget(0)
                self._planningTabs.removeTab(0)
                if w is not None:
                    w.deleteLater()
            self._trajPanels = []
            for tid in IDs:
                tab = QWidget()
                lay = QVBoxLayout(tab)
                lay.setContentsMargins(0, 0, 0, 0)
                self._planningTabs.addTab(tab, str(tid))
                self._trajPanels.append({'layout': lay, 'figure': None})
            self._trajPanelIDs = IDs

        # Single trajectory (the common case): hide the tab bar and drop the pane
        # frame so Step 1 looks like the original single-panel view.  Several
        # trajectories: show the tab bar with only a top line under the tab row.
        if len(IDs) == 1:
            self._planningTabs.tabBar().setVisible(False)
            self._planningTabs.setStyleSheet("QTabWidget::pane { border: 0px; }")
        else:
            self._planningTabs.tabBar().setVisible(True)
            self._planningTabs.setStyleSheet(
                "QTabWidget::pane { border: 0px; border-top: 1px solid palette(mid); }")

    def _showMatplotlibVisualization(self,bDeleteOnly:bool):
        AirMask=None
        if self.Config['bUseCT']:
            CTData=np.flip(self._NiftiCT[self._TrajectoryNumber].get_fdata(dtype=np.float32),axis=2)
            if self.Config['bExtractAirRegions'] and os.path.exists(self._prefix_path[self._TrajectoryNumber]+'AirRegions.nii.gz'):
                AirMask=np.flip(self._NiftiAirMask[self._TrajectoryNumber].get_fdata(dtype=np.float32),axis=2)
        
        FinalMask=np.flip(self.FinalMaskRaw[self._TrajectoryNumber],axis=2)
        T1WData=np.flip(self._T1WDataRaw[self._TrajectoryNumber],axis=2)
        voxSize=self._T1WNib[self._TrajectoryNumber].header.get_zooms()
        x_vec=np.arange(self._T1WNib[self._TrajectoryNumber].shape[0])*voxSize[0]
        x_vec-=x_vec.mean()
        y_vec=np.arange(self._T1WNib[self._TrajectoryNumber].shape[1])*voxSize[1]
        y_vec-=y_vec.mean()
        z_vec=np.arange(self._T1WNib[self._TrajectoryNumber].shape[2])*voxSize[2]
        z_vec-=z_vec.mean()
        LocFocalPoint=np.array(np.where(FinalMask==5)).flatten()
        CMapXZ=FinalMask[:,LocFocalPoint[1],:].T.copy()
        CMapYZ=FinalMask[LocFocalPoint[0],:,:].T.copy()
        CMapXY=FinalMask[:,:,LocFocalPoint[2]].T.copy()
        if self.Config['bUseCT']:
            CMapXZ[CMapXZ==2]=3
            CMapYZ[CMapYZ==2]=3
            CMapXY[CMapXY==2]=3
        
        sm=plt.cm.ScalarMappable(cmap='gray')
        alpha=self.Widget.TransparencyScrollBar.value()/100.0
        T1WXZ=sm.to_rgba(T1WData[:,LocFocalPoint[1],:].T,alpha=alpha)
        T1WYZ=sm.to_rgba(T1WData[LocFocalPoint[0],:,:].T,alpha=alpha)
        T1WXY=sm.to_rgba(T1WData[:,:,LocFocalPoint[2]].T,alpha=alpha)

        sr=['y:','w:']

        plt.rcParams['font.size']=8
        extentXZ=[x_vec.min(),x_vec.max(),z_vec.max(),z_vec.min()]
        extentYZ=[y_vec.min(),y_vec.max(),z_vec.max(),z_vec.min()]
        extentXY=[x_vec.min(),x_vec.max(),y_vec.max(),y_vec.min()]

        CTMaps=[None,None,None]
        AirMaps=[None,None,None]
        if self.Config['bUseCT']:
            CTMaps=[CTData[:,LocFocalPoint[1],:].T,
                    CTData[LocFocalPoint[0],:,:].T,
                    CTData[:,:,LocFocalPoint[2]].T]
            if AirMask is not None:
                AirMaps=[AirMask[:,LocFocalPoint[1],:].T,
                        AirMask[LocFocalPoint[0],:,:].T,
                        AirMask[:,:,LocFocalPoint[2]].T]
                
        # Render this trajectory's plots into its own tab so multiple
        # trajectories can be visualized side by side. The active trajectory
        # (self._TrajectoryNumber) selects which tab is (re)populated.
        self._ensurePlanningTabs()
        panel = self._trajPanels[self._TrajectoryNumber]

        # Clear any previous content (toolbar + canvas) from this tab.
        while (child := panel['layout'].takeAt(0)) is not None:
            w = child.widget()
            if w is not None:
                w.deleteLater()
        panel['figure'] = None

        if bDeleteOnly:
            self.AcSim.setEnabled(False)
            self.ThermalSim.setEnabled(False)
            return
        self._imMasks=[]
        self._imT1W=[]
        self._imCtMasks=[]
        self._markers=[]

        self._figMasks = Figure(figsize=(18, 6))

        self.static_canvas = FigureCanvas(self._figMasks)

        toolbar=style_nav_toolbar(NavigationToolbar2QT(self.static_canvas,self))
        panel['layout'].addWidget(toolbar)
        panel['layout'].addWidget(self.static_canvas)

        axes=self.static_canvas.figure.subplots(1,3)
        # Shrink the plotting area on the right (keeping the default left margin
        # so the leftmost subplot's y labels aren't clipped). This shifts the
        # subplots slightly left — more centered — and reserves room on the
        # right so the legend anchored past the last subplot isn't clipped.
        self._figMasks.subplots_adjust(right=0.86, wspace=0.22)
        self._axes=axes

        for CMap,T1WMap,CTMap,AirMap,extent,static_ax,vec1,vec2,c1,c2 in zip([CMapXZ,CMapYZ,CMapXY],
                                [T1WXZ,T1WYZ,T1WXY],
                                CTMaps,
                                AirMaps,
                                [extentXZ,extentYZ,extentXY],
                                axes,
                                [x_vec,y_vec,x_vec],
                                [z_vec,z_vec,y_vec],
                                [LocFocalPoint[0],LocFocalPoint[1],LocFocalPoint[0]],
                                [LocFocalPoint[2],LocFocalPoint[2],LocFocalPoint[1]]):

            if self._bSegmentedBrain :
                vmaxMask=8
            else:
                vmaxMask=5
            self._imMasks.append(static_ax.imshow(CMap,cmap=cm.jet,vmin=0,vmax=vmaxMask,extent=extent,interpolation='none',aspect='equal'))
            if CTMap is not None:
                Zm = np.ma.masked_where((CMap !=2) &(CMap!=3) , CTMap)
                self._imCtMasks.append(static_ax.imshow(Zm,cmap=cm.gray,extent=extent,aspect='equal'))               
            else:
                self._imCtMasks.append(None)

            if AirMap is not None:
                Zm = np.ma.masked_where(AirMap==0 , AirMap)
                cmap = ListedColormap(['black', (223/255,199/255,224/255,1.0)]) 
                self._imCtMasks.append(static_ax.imshow(Zm,cmap=cmap,vmin=0,vmax=1,extent=extent,aspect='equal'))
            self._imT1W.append(static_ax.imshow(T1WMap,extent=extent,aspect='equal')) 
            self._markers.append(static_ax.plot(vec1[c1],vec2[c2],'+y',markersize=14)[0])
        im = self._imMasks[-1]
        _tissue = _TissueLegendNames()
        if self.Config['bUseCT']:
            if self._bSegmentedBrain :
                values =[1,4,6,7,8]
                legends  = [_tissue[k] for k in ('scalp','brain-n.s','white m.','gray m.','CSF')]
                colors =[(0.0, 0.3, 1.0, 1.0), 
                        (0.4863,  1.0,  0.4745,   1.0),
                        (1.0,  0.5804,   0.0,  1.0),
                        (1.0,  0.1137,   0.0,  1.0),
                        (0.4980, 0.0,   0.0,    1.0)]
            else:
                values =[1,4]
                legends  = [_tissue[k] for k in ('scalp','brain')]
                colors =[(0.0, 0.3, 1.0, 1.0), 
                     (1.0, 0.40740740740740755,0.0, 1.0)]
            #we use manual color asignation 
            
        else:
            if self._bSegmentedBrain :
                values =[1,2,3,4,6,7,8]
                legends  = [_tissue[k] for k in ('scalp','cort.','trab.','brain-n.s','white m.','gray m.','CSF')]
                colors = [(0.0, 0.3, 1.0, 1.0), 
                        (0.0, 0.5020, 1.0, 1.0),
                        (0.0824,  1.0,  0.8824, 1.0),
                        (0.4863,  1.0,  0.4745,   1.0),
                        (1.0,  0.5804,   0.0,  1.0),
                        (1.0,  0.1137,   0.0,  1.0),
                        (0.4980, 0.0,   0.0,    1.0)]
                
            else:
                values =[1,2,3,4]
                legends  = [_tissue[k] for k in ('scalp','cort.','trab.','brain')]
                colors = [(0.0, 0.0, 1.0, 1.0), 
                      (0.16129032258064513, 1.0, 0.8064516129032259, 1.0), 
                      (0.8064516129032256, 1.0, 0.16129032258064513, 1.0), 
                      (1.0, 0.40740740740740755, 0.0, 1.0)]
                
        if AirMask is not None:
            values.append(values[-1]+1)
            legends.append(_tissue['Air'])
            colors.append((223/255,199/255,224/255,1.0))
            		
            #we use manual color asignation 
                
        patches = [ mpatches.Patch(color=colors[i], label=legends[i] ) for i in range(len(values)) ]
        leg=axes[-1].legend(handles=patches, bbox_to_anchor=(1.02, 1), loc=2, borderaxespad=0. )
        self._figMasks.set_facecolor(self._BackgroundColorFigures)
        leg.get_frame().set_facecolor(self._BackgroundColorFigures)
        self.Widget.TransparencyScrollBar.setEnabled(True)
        if not self.Widget.HideMarkscheckBox.isEnabled():
            self.Widget.HideMarkscheckBox.setEnabled(True)

        # Persist this tab's artists/state so HideMarks and UpdateTransparency
        # can update every trajectory's plots, not just the active one.
        panel['figure']=self._figMasks
        panel['canvas']=self.static_canvas
        panel['axes']=axes
        panel['imMasks']=self._imMasks
        panel['imT1W']=self._imT1W
        panel['imCtMasks']=self._imCtMasks
        panel['markers']=self._markers
        panel['T1WData']=T1WData
        panel['LocFocalPoint']=LocFocalPoint

        # Honor the current marker-visibility setting on the freshly built plots
        # (transparency already applied above via the live scrollbar value).
        self._applyMarkerVisibility(panel)

        # Bring the just-computed trajectory's tab to the front.
        self._planningTabs.setCurrentIndex(self._TrajectoryNumber)

    def UpdateMask(self, bDeleteOnly=False):
        self.hideClockDialog()
        self.Widget.tabWidget.setEnabled(True)
        self.AcSim.setEnabled(True)
        try:
            Data=nibabel.load(self._outnameMask[self._TrajectoryNumber])
        except:
            raise ValueError("BabelViscoInput file does not exist. This is most likely due to a crash related to high PPW, please explore using lower PPW")
        self.FinalMaskRaw[self._TrajectoryNumber]=Data.get_fdata(dtype=np.float32)
        self._FinalMask[self._TrajectoryNumber] = np.flip(self.FinalMaskRaw[self._TrajectoryNumber],axis=2)

        self._bSegmentedBrain = np.max(self.FinalMaskRaw[self._TrajectoryNumber])>5

        T1W=nibabel.load(self._T1W_resampled_fname[self._TrajectoryNumber])
        self._T1WDataRaw[self._TrajectoryNumber]=T1W.get_fdata(dtype=np.float32)
        
        self._MaskNib[self._TrajectoryNumber]=Data
        self._T1WNib[self._TrajectoryNumber]=T1W

        if self.Config['bUseCT']:
            self._NiftiCT[self._TrajectoryNumber]=nibabel.load(self._prefix_path[self._TrajectoryNumber]+'CT.nii.gz')
            AllBoneHU = np.load(self._prefix_path[self._TrajectoryNumber]+'CT-cal.npz')['UniqueHU']
            CTData=AllBoneHU[self._NiftiCT[self._TrajectoryNumber].get_fdata().astype(int)].astype(np.float32)
            self._NiftiCT[self._TrajectoryNumber]=nibabel.Nifti1Image(CTData,affine=self._NiftiCT[self._TrajectoryNumber].affine,header=self._NiftiCT[self._TrajectoryNumber].header)               
            if self.Config['bExtractAirRegions'] and os.path.exists(self._prefix_path[self._TrajectoryNumber]+'AirRegions.nii.gz'):
                self._NiftiAirMask[self._TrajectoryNumber]=nibabel.load(self._prefix_path[self._TrajectoryNumber]+'AirRegions.nii.gz')
            
        self._BackgroundColorFigures=np.array(get_color_at(self.Widget.tabWidget,10,10))/255
        self._showMatplotlibVisualization(bDeleteOnly)
        if self._TrajectoryNumber == len(self.Config['ID'])-1:
            self.Widget.vtkVisualizationqPushButton.setEnabled(True)
        if hasattr(self,'_vtk_visualization'):
            self._UpdateVTKDomain()
        self.UpdateAcousticTab()
        self.AcSim._txTabs.setCurrentIndex(0) #we default always to first tab


    @Slot()
    def OpenVTKVisualization(self):
         # --- create / re-create the VTK viewer ---
        if not hasattr(self,'_vtk_visualization'):
            self._vtk_visualization = NiftiViewerWindow(trajectories=self.Config['ID'])
            self._vtk_visualization.resize(1580, 500)
            self._vtk_visualization.show()
            self._vtk_visualization.setWindowTitle(TR("VTK NIfTI Viewer — Multi-Volume"))
            self._vtk_visualization.closed.connect(self._closingVtkVisualization)
            self._UpdateVTKDomain(bFullyPopulate=True)
        else:
            self._vtk_visualization.raise_()
            self._vtk_visualization.activateWindow()

    def _FindViewerRow(self,viewer,id):
        for n,row in enumerate(viewer._layer_panel._rows):
            if row._id == id:
                return n,row
        return -1,None

    def _UpdateVTKDomain(self,bFullyPopulate=False):

        if bFullyPopulate:
            lTraj=np.arange(len(self.Config['ID']))
        else:
            lTraj=[self._TrajectoryNumber]
        for n in lTraj:
            mask_nib=self._MaskNib[n]
            t1w_nib = self._T1WNib[n]

            # Focal-point voxel (label == 5 in the mask)
            mask_array = mask_nib.get_fdata(dtype=np.float32)
            focal_voxel = np.array(np.where(mask_array == 5)).flatten()
          
            viewer =self._vtk_visualization.viewer[n]
        
            viewer.load_base(mask_nib,
                                                focal_voxel,
                                                'Tissue Type',
                                                tissue_label=True)
            viewer.add_overlay(t1w_nib,'T1W',use_percentile=True,id='T1W')
            viewer._on_cmap_changed(0,"TissueLabel")
            viewer._layer_panel._rows[1]._opacity_slider.setValue(50)
            if self._NiftiCT[n]:
                viewer.add_overlay(self._NiftiCT[n],'CT',id='CT')
                viewer._layer_panel._rows[-1]._opacity_slider.setValue(50)
                viewer._layer_panel._rows[-1]._cutoff_edit.setText('1')
                viewer._layer_panel._rows[-1]._on_cutoff_changed()
            if self._NiftiAirMask[n]:
                viewer.add_overlay(self._NiftiAirMask[n],'Air',id='Air')
                viewer._layer_panel._rows[-1]._opacity_slider.setValue(50)
                viewer._layer_panel._rows[-1]._cutoff_edit.setText('1')
                viewer._layer_panel._rows[-1]._on_cutoff_changed()
                viewer._layer_panel._rows[-1]._cmap_combo.setCurrentIndex(4)

            if hasattr(self,'_NiftiSkull'):
                self._UpdateVTKAcResults(n)
        if hasattr(self,'_NiftiMergeAc'):
            self._UpdateVTKMergedAcResults()
        for n in lTraj:
            if hasattr(self,'_NiftiTemperature'):
                self._UpdateVTKThermal(n)
        if hasattr(self,'_NiftiMergedIntensity'):
            self._UpdateVTKMergedThermalResults()

    def UpdateNiftiAcResults(self,NiftiSkull,NiftiWater,NTraj):
        self._NiftiSkull[NTraj]=NiftiSkull
        self._NiftiWater[NTraj]=NiftiWater
        self._UpdateVTKAcResults(NTraj)

    def UpdateNiftiTemperatureResults(self,NiftiIntensity,NiftiTemperature,NTraj):
        self._NiftiIntensity[NTraj]=NiftiIntensity
        self._NiftiTemperature[NTraj]=NiftiTemperature
        self._UpdateVTKThermal(NTraj)
    
    def _UpdateVTKAcResults(self,NTraj):
        if not hasattr(self,'_vtk_visualization'):
            return
        if self._NiftiSkull[NTraj] is None:
            return
        # We remove previous entries if already available
        viewer =self._vtk_visualization.viewer[NTraj]
        for id in ['Skull','Water']:
            n,row=self._FindViewerRow(viewer,id)
            if n>=0:
                viewer._on_remove_requested(n)
        
        viewer.add_overlay(self._NiftiSkull[NTraj],
                           TR("Skull"),
                           id='Skull')
        n,row=self._FindViewerRow(viewer,'Skull')
        row._opacity_slider.setValue(100)
        row._cmap_combo.setCurrentIndex(5)
        row._cutoff_edit.setText('0.25')
        row._on_cutoff_changed()

        viewer.add_overlay(self._NiftiWater[NTraj],'Water',id='Water')
        n,row=self._FindViewerRow(viewer,'Water')
        row._cmap_combo.setCurrentIndex(5)
        row._cutoff_edit.setText('0.25')
        row._on_cutoff_changed()
        row._eye_btn.setChecked(False)
        #we select skull for default windowing
        n,row=self._FindViewerRow(viewer,'Skull')
        row._wl_btn.click()

    def _UpdateVTKThermal(self,NTraj):
        if not hasattr(self,'_vtk_visualization'):
            return
        if self._NiftiIntensity[NTraj] is None:
            return
        # We remove previous entries if already available
        viewer =self._vtk_visualization.viewer[NTraj]
        for id in ['Intensity','Temperature']:
            n,row=self._FindViewerRow(viewer,id)
            if n>=0:
                viewer._on_remove_requested(n)
        # We hide  pressure fields
        for id in ['Water','Skull','MergedAc']:
            n,row=self._FindViewerRow(viewer,id)
            if n>=0:
                row._eye_btn.setChecked(False)
        viewer.add_overlay(self._NiftiIntensity[NTraj],'Intensity',id='Intensity')
        n,row=self._FindViewerRow(viewer,'Intensity')
        row._opacity_slider.setValue(100)
        row._cmap_combo.setCurrentIndex(5)
        row._cutoff_edit.setText('0.1')
        row._on_cutoff_changed()

        viewer.add_overlay(self._NiftiTemperature[NTraj],'Temperature',id='Temperature')
        n,row=self._FindViewerRow(viewer,'Temperature')
        row._cmap_combo.setCurrentIndex(5)
        row._cutoff_edit.setText('37.05')
        row._on_cutoff_changed()
        row._eye_btn.toggle()
        n,row=self._FindViewerRow(viewer,'Intensity')
        row._wl_btn.click()

    def UpdateNiftiMergedAcResults(self,NiftiMergeAc):
        self._NiftiMergeAc=NiftiMergeAc
        self._UpdateVTKMergedAcResults()

    def _UpdateVTKMergedAcResults(self):
        if not hasattr(self,'_vtk_visualization'):
            return
        # We remove previous entries if already available
        for viewer in self._vtk_visualization.viewer:
            for id in ['MergedAc']:
                n,row=self._FindViewerRow(viewer,id)
                if n>=0:
                    viewer._on_remove_requested(n)
    
            # We hide  pressure fields
            for id in ['Water','Skull']:
                n,row=self._FindViewerRow(viewer,id)
                if n>=0:
                    row._eye_btn.setChecked(False)

            viewer.add_overlay(self._NiftiMergeAc,'MergedAc',id='MergedAc')
            n,row=self._FindViewerRow(viewer,'MergedAc')
            row._opacity_slider.setValue(100)
            row._cmap_combo.setCurrentIndex(5)
            row._cutoff_edit.setText('0.25')
            row._on_cutoff_changed()

    def UpdateNiftiMergedThermalResults(self,NiftiIntensity,NiftiTemperature):
        self._NiftiMergedIntensity=NiftiIntensity
        self._NiftiMergedTemperature=NiftiTemperature
        self._UpdateVTKMergedThermalResults()

    def _UpdateVTKMergedThermalResults(self):
        if not hasattr(self,'_vtk_visualization'):
            return
        # We remove previous entries if already available
        for viewer in self._vtk_visualization.viewer:
            for id in ['MergedTemperature','MergedIntensity']:
                for n,row in enumerate(viewer._layer_panel._rows):
                    if row._id == id:
                        viewer._on_remove_requested(n)
                        break

            for id in ['Water','Skull','MergedAc','Intensity','Temperature']:
                for n,row in enumerate(viewer._layer_panel._rows):
                    if row._id == id:
                        row._eye_btn.setChecked(False)
                        break
            viewer.add_overlay(self._NiftiMergedIntensity,'MergedIntensity',id='MergedIntensity')
            n,row=self._FindViewerRow(viewer,'MergedIntensity')
            row._opacity_slider.setValue(100)
            row._cmap_combo.setCurrentIndex(5)
            row._cutoff_edit.setText('0.1')
            row._on_cutoff_changed()

            viewer.add_overlay(self._NiftiMergedTemperature,'MergedTemperature',id='MergedTemperature')
            n,row=self._FindViewerRow(viewer,'MergedTemperature')
            row._cmap_combo.setCurrentIndex(5)
            row._cutoff_edit.setText('37.05')
            row._on_cutoff_changed()
            row._eye_btn.toggle()
            n,row=self._FindViewerRow(viewer,'MergedIntensity')
            row._wl_btn.click()
            

    @Slot()
    def _closingVtkVisualization(self):
        delattr(self,'_vtk_visualization')

    def _applyMarkerVisibility(self,panel):
        mc=[0.75, 0.75, 0.0,1.0]
        if self.Widget.HideMarkscheckBox.isChecked():
            mc[3] = 0.0
        for m in panel['markers']:
            m.set_markerfacecolor(mc)
            m.set_markeredgecolor(mc)

    @Slot()
    def HideMarks(self,v):
        # Apply to every trajectory tab so the toggle stays consistent.
        for panel in getattr(self,'_trajPanels',[]):
            if panel.get('figure') is None:
                continue
            self._applyMarkerVisibility(panel)
            panel['figure'].canvas.draw_idle()

    def _applyTransparency(self,panel):
        alpha=self.Widget.TransparencyScrollBar.value()/100.0
        sm=plt.cm.ScalarMappable(cmap='gray')
        T1WData=panel['T1WData']
        loc=panel['LocFocalPoint']
        T1WXZ=sm.to_rgba(T1WData[:,loc[1],:].T,alpha=alpha)
        T1WYZ=sm.to_rgba(T1WData[loc[0],:,:].T,alpha=alpha)
        T1WXY=sm.to_rgba(T1WData[:,:,loc[2]].T,alpha=alpha)
        for im,T1WMap in zip(panel['imT1W'],
                                    [T1WXZ,T1WYZ,T1WXY]):
            im.set_data(T1WMap)

    @Slot()
    def UpdateTransparency(self):
        # Apply to every trajectory tab so the slider affects all plots.
        for panel in getattr(self,'_trajPanels',[]):
            if panel.get('figure') is None:
                continue
            self._applyTransparency(panel)
            panel['figure'].canvas.draw_idle()
            
          
    def GetExport(self):
        ExtraConfig ={}
        ExtraConfig['Frequency']=self._Frequency
        ExtraConfig['PPW']=self._BasePPW
        if self.Config['bUseCT']:
            if self.Config['CTType'] in [1,2,3]:
                ExtraConfig['HUThreshold']=self.Widget.HUTreshold.value()
            else:
                ExtraConfig['DensityThreshold']=self.Widget.HUTreshold.value()
            if self.Config['CTType'] in [2,3]: #ZTE or PETRA
                ExtraConfig['ZTERange']=self.Widget.ZTERangeSlider.value()
        with open(self._trackingtimefile,'r') as f:
            self._TrackingTime=yaml.load(f,yaml.SafeLoader)
        return self.Config | ExtraConfig | self._TrackingTime
    
    ##
    def SetSuccesCode(self):
        self.RETURN_CODE = ReturnCodes['SUCCES']

    def SetErrorDomainCode(self):
        self.RETURN_CODE = ReturnCodes['ERROR_DOMAIN']

    def SetErrorAcousticsCode(self):
        self.RETURN_CODE = ReturnCodes['ERROR_ACOUSTICS']
        
    def UpdateComputationalTime(self,step,steptime):
        if os.path.isfile(self._trackingtimefile):
            with open(self._trackingtimefile,'r') as f:
                self._TrackingTime=yaml.load(f,yaml.SafeLoader)
        if step == 'domain':
            self._TrackingTime['Calculation time domain']=steptime
        elif step == 'ultrasound':
            self._TrackingTime['Calculation time ultrasound']=steptime
        elif step == 'thermal':
            self._TrackingTime['Calculation time thermal']=steptime
        else:
            raise ValueError('type of step to track time not valid -'+step)
        with open(self._trackingtimefile,'w') as f:
            yaml.dump(self._TrackingTime,f,yaml.SafeDumper)
        try:   # record the execution-times artifact (no-op outside server mode)
            from ArtifactIO import record as _rec
            _rec(self._trackingtimefile)
        except Exception:
            pass

    def CommomAcOptions(self):
        kargs={}
        kargs['bUseCT']=self.Config['bUseCT']
        kargs['CTMapCombo']=self.Config['CTMapCombo']
        kargs['bUseRayleighForWater']=self.Config['bUseRayleighForWater']
        kargs['bSaveStress']=self.Config['bSaveStress']
        kargs['bSaveDisplacement']=self.Config['bSaveDisplacement']
        kargs['bForceHomogenousMedium']=self.Config['bForceHomogenousMedium']
        kargs['HomogenousMediumValues']=self.Config['HomogenousMediumValues']
        kargs['bExtractAirRegions']=self.Config['bExtractAirRegions']   
        kargs['bPETRA'] = False
        if kargs['bUseCT']:
            if self.Config['CTType']==3:
                kargs['bPETRA']=True
            elif self.Config['CTType']==4:
                kargs['bDensity']=True
        kargs['OptimizedWeightsFile']=self.Config['TxOptimizedWeights'][self.Config['TxSystem']]
        kargs['bTVUS_OPERATION']=self.Config['bTVUS_OPERATION']
        return kargs
    
    def LogTelemetry(self,entry):
        msgLevel = int(entry.split(':')[1][1])
        if self.Config['TelemetryLevel'] >= msgLevel:
            self._TelmetryMsgs.append({'time':time.time()-self._TimeStart,'event':entry})

    def SendTelemetry(self,waittocomplete=False):
        #we will break in segments of 
        # Report the build, not just the version: without this every dev and
        # test build is indistinguishable from the release of the same version.
        AppVersion=self.Config['version'].rstrip()
        if self.Config.get('BuildLabel',''):
            AppVersion+=' ['+self.Config['BuildLabel']+']'
        send_telemetry('BabelBrain log',
                       idpath=_LocationInstallID,
                       session_date=_date_session,
                       APP_VERSION=AppVersion,
                       data=self._TelmetryMsgs,
                       waittocomplete=waittocomplete)
        self._TelmetryMsgs=[] #we clean the list

    def AllAcFieldsDone(self):
        return all(x is not None for x in self._NiftiSkull)
    
    def AllThermalFieldsDone(self):
        return all(x is not None for x in self._NiftiTemperature)
        

def get_color_at(widget, x,y):
    pixmap = QPixmap(widget.size())
    widget.render(pixmap)
    return pixmap.toImage().pixelColor(x,y).getRgb()


class RunMaskGeneration(QObject):
    '''
    Worker class for running mask generation in a separate process.
    '''
    finished = Signal(object)
    endError = Signal()

    logTelemetry = Signal(str)

    def __init__(self,mainApp):
        super(RunMaskGeneration, self).__init__()
        self._mainApp=mainApp

    def run(self):
        '''
        Execute the mask generation process in a separate process.

        Emits
        -----
        finished : Signal
            Emitted when mask generation completes successfully.
        endError : Signal
            Emitted if an error occurs during mask generation.
        '''

        print("*"*40)
        print("*"*5+" Calculating mask.. BE PATIENT... it can take a couple of minutes...")
        print("*"*40)

        deviceName=self._mainApp.Config['ComputingDevice']
        COMPUTING_BACKEND=self._mainApp.Config['ComputingBackend']

        Widget=self._mainApp.Widget

        T1WIso= self._mainApp.Config['T1WIso']
        T1W= self._mainApp.Config['T1W']

        Frequency=  self._mainApp._Frequency
        SmallestSoS= GetSmallestSOS(Frequency,bShear=True)

        BasePPW=self._mainApp._BasePPW
        SpatialStep=np.round(SmallestSoS/Frequency/BasePPW*1e3,3) #step of mask to reconstruct , mm
        self.logTelemetry.emit(f"CTS:L3:S1: Frequency={Frequency} PPW={BasePPW}")
        print("Frequency, SmallestSoS, BasePPW,SpatialStep",Frequency, SmallestSoS, BasePPW,SpatialStep)

        prefix=self._mainApp._prefix[self._mainApp._TrajectoryNumber]
        TrajectoryNumber=self._mainApp._TrajectoryNumber
        print("Config['Mat4Trajectory']",self._mainApp.Config['Mat4Trajectory'])

        #first we ensure we have isotropic scans at 1 mm required to get affine matrix at 1.0 mm isotropic
        save_T1W_iso(T1W,T1WIso)

        kargs={}
        kargs['SimbNIBSDir']=self._mainApp.Config['simbnibs_path']
        kargs['SimbNIBSType']=self._mainApp.Config['SimbNIBSType']
        kargs['CoregCT_MRI']=self._mainApp.Config['CoregCT_MRI']
        kargs['TrajectoryType']=self._mainApp.Config['TrajectoryType']
        kargs['Mat4Trajectory']=self._mainApp.ReadTrajectory() #we pass now the ndarray
        kargs['T1Source_nii']=T1W
        kargs['T1Conformal_nii']=T1WIso
        kargs['SpatialStep']=SpatialStep
        kargs['Location']=[0,0,0] #This coordinate will be ignored
        kargs['prefix']=prefix
        kargs['TrajectoryNumber']=TrajectoryNumber
        kargs['bFlipINifti']=self._mainApp.AcSim.FlipSteeringX
        kargs['bFlipJNifti']=self._mainApp.AcSim.FlipSteeringY
        kargs['bPlot']=False
        # name the master domain folder (MasterDomain_<Frequency>_<PPW>_<CT input>)
        kargs['Frequency']=Frequency
        kargs['BasePPW']=BasePPW
        if self._mainApp.Config['bUseCT']:
            kargs['CT_or_ZTE_input']=self._mainApp.Config['CT_or_ZTE_input']
            kargs['CTType']=self._mainApp.Config['CTType']
            if kargs['CTType'] in [2,3]:
                kargs['ZTERange']=Widget.ZTERangeSlider.value()
            if kargs['CTType'] in [1,2,3]:
                kargs['HUThreshold']=Widget.HUTreshold.value()
            else:
                assert(kargs['CTType']==4)
                kargs['DensityThreshold']=Widget.HUTreshold.value()
                kargs['RegionAirCT']=[0.01, 10] # air density values

        kargs['bTVUS_OPERATION']=self._mainApp.Config['bTVUS_OPERATION']
            
        def ValidParam(k):
            #here we screen out parameters that are irrelevant for Step 1
            if '_Correction' not in k and k not in ['BaselineTemperature','bSaveStress',
                                                    'bSaveDisplacement','LimitBHTEIterationsPerProcess',
                                                    'bForceHomogenousMedium','HomogenousMediumValues',
                                                    'bForceNoAbsorptionSkullScalp',
                                                    'TxOptimizedWeights',
                                                    'PlanTUSRoot',
                                                    'TelemetryLevel',
                                                    'NumberTransducers']:
                return True
            else:
                return False
        #advanced parameters
        for k in self._mainApp._DefaultOptions.keys():
            if ValidParam(k):
                kargs[k]=self._mainApp.Config[k] 
        
        bForceFullRecalculation = False
        if os.path.isfile(self._mainApp.Config['AdvancedParamsFile']):
            print('Advance params file',self._mainApp.Config['AdvancedParamsFile'])
            with open(self._mainApp.Config['AdvancedParamsFile'],'r') as f:
                PrevParams=yaml.load(f,yaml.SafeLoader)
            bForceFullRecalculation=False
            for k in self._mainApp._DefaultOptions.keys():
                if ValidParam(k): 
                    if k not in PrevParams: #if a new parameter was added in a new release, we force recalculations
                        bForceFullRecalculation=True
                        print('PrevParamsFile - Parameter',k,'is not present in prevparams')
                        break
            if not bForceFullRecalculation:
                for k in PrevParams:
                    if ValidParam(k) and k in kargs: 
                       if kargs[k] != PrevParams[k]: #if a parameter changed, we force recalculations
                                print('PrevParamsFile - Parameter',k,'is differemt',kargs[k],PrevParams[k])
                                bForceFullRecalculation=True
                                break
        else:
            #in case no file of params have been saved, we compare with defaults, which is compatible with previous releases of BabelBrain
            for k in self._mainApp._DefaultOptions.keys():
                if ValidParam(k):
                    if kargs[k] != getattr(self._mainApp._DefaultOptions,k): #if a parameter is different from default, we force recalculations
                        print('Defaults - Parameter',k,'is differemt',kargs[k],getattr(self._mainApp._DefaultOptions,k))
                        bForceFullRecalculation=True
                        break
        if bForceFullRecalculation and MasterDomain.IsMasterDomainEnabled():
            # the master domain manifest records every parameter it depends on (and the SHA256 of
            # the inputs), so it is rebuilt only when one of those changed; a change in a
            # per-trajectory parameter (e.g. TrabecularProportion) then only needs the extraction
            print('Advanced parameters changed: the master domain checks which ones require a rebuild')
            bForceFullRecalculation=False
        kargs['bForceFullRecalculation']=bForceFullRecalculation
            
        # now we save the parameters for future comparison
        NewParams={}
        for k in self._mainApp._DefaultOptions.keys():
            if ValidParam(k):
                NewParams[k]=kargs[k]
            
        with open(self._mainApp.Config['AdvancedParamsFile'],'w') as f:
            yaml.safe_dump(NewParams,f)

        
        # Start mask generation as separate process.
        queue=Queue()
        maskWorkerProcess = Process(target=CalculateMaskProcess, 
                                    args=(queue,
                                         COMPUTING_BACKEND,
                                         deviceName),
                                    kwargs=kargs)
        maskWorkerProcess.start()      
        # progress.
        T0=time.time()
        bNoError=True
        while maskWorkerProcess.is_alive():
            time.sleep(0.1)
            while queue.empty() == False:
                cMsg=queue.get()
                if type(cMsg) is str:
                    print(cMsg,end='')
                    if 'CTS:' in cMsg:
                        self.logTelemetry.emit(cMsg)
                    if '--Babel-Brain-Low-Error' in cMsg:
                        bNoError=False
                        self.logTelemetry.emit("CTS:L2:S1: "+cMsg)
                elif type(cMsg) is dict:
                    output_files=cMsg
                else:
                    print('WARNING: Unknown type of message from thread:', type(cMsg))

        maskWorkerProcess.join()
        while queue.empty() == False:
            cMsg=queue.get()
            if type(cMsg) is str:
                print(cMsg,end='')
                if 'CTS:' in cMsg:
                    self.logTelemetry.emit(cMsg)
                if '--Babel-Brain-Low-Error' in cMsg:
                    bNoError=False
                    self.logTelemetry.emit("CTS:L2:S1: "+cMsg)
            elif type(cMsg) is dict:
                output_files=cMsg
            else:
                print('WARNING: Unknown type of message from thread:', type(cMsg))
        if bNoError:
            TEnd=time.time()
            TotalTime = TEnd-T0
            print('Total time',TotalTime)
            print("*"*40)
            print("*"*5+" DONE calculating mask.")
            print("*"*40)
            self.logTelemetry.emit("CTS:L2:S1: TOTAL TIME " + str(TotalTime))
            self._mainApp.UpdateComputationalTime('domain',TotalTime)
            self.finished.emit(output_files)
        else:
            print("*"*40)
            print("*"*5+" Error in execution.")
            print("*"*40)
            self.endError.emit()
def _apply_color_scheme(app):
    """Apply an application-level stylesheet that keeps text readable in dark mode.

    Qt enters "stylesheet mode" for any widget that has even a partial stylesheet
    (including empty ones from Qt Designer .ui files).  In that mode, unspecified
    properties no longer inherit from the system palette, so text can stay dark on
    dark backgrounds.  Setting palette(window-text) at the *application* level has
    the lowest CSS specificity, so it provides a safe default while intentionally
    colored widgets (blue accent labels, green/red status buttons) override it.
    """
    bg = app.palette().color(QPalette.Window)
    is_dark = bg.lightness() < 128
    if is_dark:
        app.setStyleSheet(
            "QWidget { color: palette(window-text); }"
            " QLabel { background: transparent; }"
        )
    else:
        app.setStyleSheet("")


def main():
    '''
    Main entry point for the BabelBrain application.
    Handles argument parsing, GUI initialization, and application execution.
    '''
    global bINUSE_INSIDE_BRAINSIGHT
    if os.getenv('FSLDIR') is None:
        os.environ['FSLDIR']='/usr/local/fsl'
        os.environ['FSLOUTPUTTYPE']='NIFTI_GZ'
        os.environ['PATH']=os.environ['PATH']+':'+'/usr/local/fsl/bin'

    class MyParser(argparse.ArgumentParser):
        def error(self, message):
            sys.stderr.write('error: %s\n' % message)
            self.print_help()
            sys.exit(10)
    
    parser = MyParser(prog='BabelBrain', usage='python %(prog)s.py [options]',description='Run BabelBrain simulation',  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-bInUseWithBrainsight', action='store_true')
    # Scripting / integration entry (works in the frozen binary too):
    #   BabelBrain --execute script.py    run a Python script, then quit (exit 0/non-0)
    #   BabelBrain --code "..."           run an inline snippet
    #   --headless                        no window (Qt offscreen), for CI
    #   --do-not-use-last-selection       do NOT seed inputs from the last GUI session
    #                                     (by default scripted inputs are seeded from it)
    parser.add_argument('--execute', metavar='SCRIPT.py', default=None,
                        help='Run a Python script against the app, then exit.')
    parser.add_argument('--code', metavar='"CODE"', default=None,
                        help='Run an inline Python snippet against the app, then exit.')
    parser.add_argument('--headless', action='store_true',
                        help='Run without a visible window (Qt offscreen platform). '
                             'Without this flag the GUI is shown while the script runs. '
                             'The VTK viewer renders offscreen, so scripted screenshots '
                             '(grab_screenshot) still work; set QT_SCALE_FACTOR=2 for '
                             'Retina-resolution captures.')
    parser.add_argument('--keep-open', action='store_true',
                        help='Leave BabelBrain open and interactive after the script '
                             'finishes (default: close and exit). Ignored with --headless.')
    parser.add_argument('--do-not-use-last-selection', dest='use_last_selection',
                        action='store_false', default=True,
                        help='Do not seed scripted inputs from the last GUI selection '
                             '(seeding is the default; explicit launch() inputs override it).')
    # Add special handling for TVUS - TransSpine Ultrasound Stimulation 
    parser.add_argument('-bTVUSOperation', action='store_true')
    parser.add_argument('-language', default=None,
                        help="UI language for this run ('en', 'fr', ..., or "
                             "'system' to follow the OS). Overrides the stored "
                             "preference set in Advanced Options; useful when "
                             "the UI is in a language you cannot read.")
    
    # Server mode (v0): expose the pipeline over a small HTTP/JSON job API.
    parser.add_argument('--serve', action='store_true',
                        help='Run BabelBrain as a job server (HTTP/JSON). See server.py.')
    parser.add_argument('--serve-host', default='127.0.0.1',
                        help='Server bind address (default localhost).')
    parser.add_argument('--serve-port', type=int, default=8760,
                        help='Server port.')
    parser.add_argument('--serve-token', default=None,
                        help='Optional bearer token required on all endpoints '
                             '(or set BABEL_SERVER_TOKEN). Required when binding a '
                             'non-loopback --serve-host.')
    parser.add_argument('--serve-certfile', default=None,
                        help='PEM certificate (chain) to serve over HTTPS instead '
                             'of plain HTTP (or BABEL_SERVER_CERTFILE).')
    parser.add_argument('--serve-keyfile', default=None,
                        help='PEM private key for --serve-certfile '
                             '(or BABEL_SERVER_KEYFILE).')
    parser.add_argument('--serve-cafile', default=None,
                        help='CA bundle to REQUIRE and verify client certificates '
                             '(mutual TLS; or BABEL_SERVER_CAFILE).')
    parser.add_argument('--serve-workspace-root', default=None,
                        help='Parent directory for temp upload workspaces '
                             '(default: system temp; or BABEL_SERVER_WORKSPACE_ROOT).')
    parser.add_argument('--serve-session-timeout', type=int, default=0,
                        help='Idle seconds before a persistent (keep_alive) session '
                             'is auto-closed (0 = never; or BABEL_SERVER_SESSION_TIMEOUT).')
    parser.add_argument('--serve-allow-custom-transducers', action='store_true',
                        help='Allow clients to upload a user-created (custom) '
                             'transducer for the server to run. The server IMPORTS '
                             'that client-generated Python, so this is off by '
                             'default and must be enabled deliberately; only do so '
                             'for clients you trust as much as the server account '
                             '(or BABEL_SERVER_ALLOW_CUSTOM_TX=1).')
    parser.add_argument('--print-GPUs-available', action='store_true',
                        help='List the GPUs the server can use (index: name [backend]) '
                             'and exit.')
    parser.add_argument('--use-GPUs', default=None,
                        help='Comma-separated GPU indices (from --print-GPUs-available) '
                             'the server may schedule jobs onto (default: all; or '
                             'BABEL_SERVER_USE_GPUS). Enables concurrent multi-GPU runs.')

    # parse_known_args so platform-injected args (e.g. macOS -psn_...) don't
    # abort — but still reject genuine typos/unknown flags (e.g. --server instead
    # of --serve) with a clear message instead of silently ignoring them.
    args, _unknown = parser.parse_known_args()
    _unknown = [a for a in _unknown if not a.startswith('-psn_')]
    if _unknown:
        parser.print_usage(sys.stderr)
        sys.stderr.write("error: unrecognized arguments: %s\n" % " ".join(_unknown))
        sys.stderr.write("Run 'python BabelBrain.py --help' for the list of options.\n")
        sys.exit(2)

    if args.headless:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        # No display: skip the matplotlib canvas rendering in the Step 2/3 result
        # views. The data/table work still runs (the table feeds the CSV export);
        # only the drawing is skipped — see the _showMatplotlibVisualization guards.
        os.environ.setdefault('BABEL_NO_PLOTS', '1')

    app = QApplication([])
    _apply_color_scheme(app)

    # Install the UI string catalogues before ANY widget is built: Qt resolves a
    # translation when the string is used, and the forms set their text once, at
    # construction time. This has to sit above the --print-GPUs-available,
    # scripting and server branches below, since each of those builds widgets.
    # The CLI flag is a one-off override; otherwise use the stored per-user
    # preference (Advanced Options -> Interface). Both go through
    # resolve_language(), which maps 'system' onto the OS locale and falls back
    # to English when the requested catalogue is not present.
    _language = Localization.resolve_language(
        args.language if args.language else Localization.get_ui_language())
    _installed = Localization.install_translators(
        app, language=_language,
        mode=Localization.mode_for_config(args.bTVUSOperation))
    if _installed:
        print('Localization: ' + ', '.join(_installed))

    # List the GPUs the server could schedule onto, then exit. Needs the
    # QApplication above (GPU discovery goes through the SelFiles widget).
    if getattr(args, 'print_GPUs_available', False):
        import server
        server.print_available_gpus()
        sys.exit(0)

    # Scripting mode: hand control to the scripting engine and exit with its code.
    if args.execute or args.code:
        import scripting
        sys.exit(scripting.run_scripting(app, args))

    # Server mode: run the HTTP job server + Qt loop until interrupted.
    if args.serve:
        import server
        sys.exit(server.run_server(app, args))
    # Re-apply if the user switches dark/light mode while the app is running.
    # colorSchemeChanged is available from Qt 6.5; guard for older installs.
    try:
        QGuiApplication.styleHints().colorSchemeChanged.connect(
            lambda: _apply_color_scheme(app)
        )
    except AttributeError:
        pass

    bTVUS_OPERATION=args.bTVUSOperation

    selwidget = SelFiles(bTVUS_OPERATION=bTVUS_OPERATION)

    prevConfig=GetLatestSelection()

    # First-launch telemetry consent. Shown before any input dialog so the
    # user's choice is recorded once and reused for every subsequent run.
    if prevConfig is None or 'TelemetryLevel' not in prevConfig:
        from Telemetry.TelemetryConsentDialog import TelemetryConsentDialog
        consent = TelemetryConsentDialog()
        consent.exec()
        SaveTelemetryLevelToConfig(consent.selected_level())
        if prevConfig is None:
            prevConfig = {}
        prevConfig['TelemetryLevel'] = consent.selected_level()

    bFullPrevConfig=False

    if prevConfig is not None:
        bFullPrevConfig = 'simbnibs_path' in prevConfig

    if prevConfig is not None and bFullPrevConfig:
        selwidget.ui.SimbNIBSlineEdit.setText(prevConfig['simbnibs_path'])
        selwidget.ui.T1WlineEdit.setText(prevConfig['T1W'])
        selwidget.ui.TrajectorylineEdit.setText(prevConfig['Mat4Trajectory'])
        selwidget.ui.ThermalProfilelineEdit.setText(prevConfig['ThermalProfile'])
        if 'last_custom_tx_yaml' in prevConfig:
            selwidget.custom_transducer_config = prevConfig['last_custom_tx_yaml']
        if 'CT_or_ZTE_input' in prevConfig:
            selwidget.ui.CTlineEdit.setText(prevConfig['CT_or_ZTE_input'])
            selwidget.ui.CTTypecomboBox.setCurrentIndex(prevConfig['CTType'])
        if 'CTMapCombo' in prevConfig:
            selwidget.ui.CTMappingcomboBox.setCurrentIndex(selwidget._dfCTParams.index.get_loc(tuple(prevConfig['CTMapCombo'])))
        if 'SimbNIBSType' in prevConfig:
            SimbNIBSType=prevConfig['SimbNIBSType']
            if SimbNIBSType =='charm':
                SimbNIBSTypeint=0
            else:
                SimbNIBSTypeint=1
            selwidget.ui.SimbNIBSTypecomboBox.setCurrentIndex(SimbNIBSTypeint)
        if 'TrajectoryType' in prevConfig:
            TrajectoryType=prevConfig['TrajectoryType']
            if TrajectoryType =='brainsight':
                TrajectoryTypeint=0
            elif TrajectoryType =='slicer':
                TrajectoryTypeint=1
            else:
                assert(TrajectoryType=='localite')
                TrajectoryTypeint=2
            selwidget.ui.TrajectoryTypecomboBox.setCurrentIndex(TrajectoryTypeint)
        if 'CoregCT_MRI' in prevConfig:
            selwidget.ui.CoregCTcomboBox.setCurrentIndex(prevConfig['CoregCT_MRI'])
        if 'ComputingBackend' in prevConfig:
            if prevConfig['ComputingBackend']==0:
                Backend=''
                GPU='CPU'
            else:
                GPU=prevConfig['ComputingDevice']
                Backend=''
                if prevConfig['ComputingBackend']==1:
                    Backend='CUDA'
                elif prevConfig['ComputingBackend']==2:
                    Backend='OpenCL'
                elif prevConfig['ComputingBackend']==3:
                    Backend='Metal'
                elif prevConfig['ComputingBackend']==4:
                    Backend='MLX'
                elif prevConfig['ComputingBackend']==5:
                    Backend='Server'
                if len(Backend)>0:
                    selwidget.SelectComputingEngine(GPU=GPU,Backend=Backend)

        if 'TxSystem' in prevConfig:
            if 'is_custom_tx' in prevConfig:
                selwidget.SelectTxSystem(prevConfig['TxSystem'],prevConfig['is_custom_tx'])
            else:
                selwidget.SelectTxSystem(prevConfig['TxSystem'])
        if 'MultiPoint' in prevConfig:
            if prevConfig['EnableMultiPoint']:
                selwidget.ui.MultiPointTypecomboBox.setCurrentIndex(1)
            if len(prevConfig['MultiPoint'].strip())>0:
                selwidget.ui.MultiPointlineEdit.setText(prevConfig['MultiPoint'])
                
    AltOutputFilesPath=None
    BrainsightJSONInput=None
    if args.bInUseWithBrainsight:
        bINUSE_INSIDE_BRAINSIGHT = True
        #Brainsight 2.6+ leaves BabelBrainInput.json; older versions use the legacy text files
        if BrainsightSync.IsJSONSyncRequested(_BrainsightSyncPath):
            Brainsight,BrainsightJSONInput=GetInputFromBrainsightJSON()
        else:
            Brainsight,header=GetInputFromBrainsight()
        assert(Brainsight is not None)
        selwidget.ui.SimbNIBSlineEdit.setText(Brainsight['simbnibs_path'])
        selwidget.ui.T1WlineEdit.setText(Brainsight['T1W'])
        selwidget.ui.TrajectorylineEdit.setText(Brainsight['Mat4Trajectory'])
        selwidget.ui.TrajectoryTypecomboBox.setCurrentIndex(0)
        AltOutputFilesPath=Brainsight['outputfiles_path']

    icon = QIcon(os.path.join(resource_path(__file__),'Proteus-Alciato-logo.png'))
    app.setWindowIcon(icon)


    ret=selwidget.exec()
    if ret ==-1:
        sys.exit(ReturnCodes['CANCEL_OR_INCOMPLETE'])
    
    widget = BabelBrain(selwidget,
                        bInUseWithBrainsight=args.bInUseWithBrainsight,
                        AltOutputFilesPath=AltOutputFilesPath,
                        BrainsightJSONInput=BrainsightJSONInput,
                        bTVUS_OPERATION=bTVUS_OPERATION)
    widget.show()
    retcode=app.exec()
    if (retcode==0):
        sys.exit(widget.RETURN_CODE)
    else:
        return retcode
