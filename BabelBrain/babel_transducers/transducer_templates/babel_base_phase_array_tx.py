'''
Base Class for Tx concave phase array GUI, not to be instantiated directly
'''
# This Python file uses the following encoding: utf-8

import os
import time
from multiprocessing import Process,Queue

import numpy as np
import nibabel
from BabelViscoFDTD.H5pySimple import ReadFromH5py
from matplotlib.figure import Figure
from PySide6.QtCore import Signal, Slot, QObject
from PySide6.QtWidgets import QFileDialog, QMessageBox

from babel_transducers.transducer_templates.babel_base_tx import BabelBaseTx
from CalculateFieldProcess import CalculateFieldProcess
from GUIComponents.ScrollBars import ScrollBars as WidgetScrollBars

class BabelBasePhaseArray(BabelBaseTx):
    def __init__(self,parent=None,MainApp=None,tx_config_file=None,step_2_form=None):
        super().__init__(parent,MainApp,tx_config_file,step_2_form)
        self.static_canvas=None
        self._MultiPoint = None #if None, the default is to run one single focal point

    def _WirePanel(self):
        print('BabelBasePhaseArray wire panel')
        self.Widget.IsppaScrollBars = WidgetScrollBars(parent=self.Widget.IsppaScrollBars,MainApp=self)

        for spinbox,ID in zip([self.Widget.XSteeringSpinBox,
                               self.Widget.YSteeringSpinBox,
                               self.Widget.ZSteeringSpinBox],
                               ['X','Y','Z']):

            spinbox.setMinimum(self.Config['Minimal'+ID+'Steering']*1e3)
            spinbox.setMaximum(self.Config['Maximal'+ID+'Steering']*1e3)
            spinbox.setValue(0.0)

        if hasattr(self.Widget,'DistanceConeToFocusSpinBox'):
            self.Widget.DistanceConeToFocusSpinBox.setMinimum(self.Config['MinimalDistanceConeToFocus']*1e3)
            self.Widget.DistanceConeToFocusSpinBox.setMaximum(self.Config['MaximalDistanceConeToFocus']*1e3)
            self.Widget.DistanceConeToFocusSpinBox.setValue(self.Config['DefaultDistanceConeToFocus']*1e3)

        self.Widget.MultifocusLabel.setVisible(False)
        self.Widget.SelCombinationDropDown.setVisible(False)
        while self.Widget.SelCombinationDropDown.count()>0:
            self.Widget.SelCombinationDropDown.removeItem(0)
        self.Widget.SelCombinationDropDown.addItem('ALL') # Add this will cover the case of single focus

        self.Widget.ZSteeringSpinBox.valueChanged.connect(self.ZSteeringUpdate)
        self.Widget.RefocusingcheckBox.stateChanged.connect(self.EnableRefocusing)

        self.Widget.XMechanicSpinBox.valueChanged.connect(self.EnableRefocusing)
        self.Widget.YMechanicSpinBox.valueChanged.connect(self.EnableRefocusing)
        
        if hasattr(self.Widget,'DistanceConeToFocusSpinBox'):
            self.Widget.ZMechanicSpinBox.setVisible(False) #for these Tx, we disable ZMechanic as this is controlled by the distance cone to focus
            self.Widget.ZMechaniclabel.setVisible(False)
            self.Widget.DistanceConeToFocusSpinBox.valueChanged.connect(self.EnableRefocusing)
        else:
            self.Widget.ZMechanicSpinBox.valueChanged.connect(self.EnableRefocusing)
        self.Widget.CalculateMechAdj.clicked.connect(self.CalculateMechAdj)
        self.Widget.CalculateMechAdj.setEnabled(False)
        if self._MainApp.Config['TrajectoryType']!='localite':
            self.Widget.ApplyFeasibleTraj.clicked.connect(self.ApplyFeasibleTrajectory)
        else:
            self.Widget.ApplyFeasibleTraj.setVisible(False)


    def  mechanical_xy_from_feasible_ras_mm(self, ras_mm):
        '''Raw domain X/Y (mm) from a feasible RAS point to the intended target.

        Same math as Sam's CalcRayXYDistance.py: intended = label 5 in the
        Step 1 *BabelViscoInput.nii.gz (the trajectory BabelBrain was launched
        with). Keeps that intended point at the center of Step 2/3.
        '''

        # Sam's CalcRayXYDistance.py, verbatim (label 5 = intended target).
        ras = np.array([float(ras_mm[0]), float(ras_mm[1]), float(ras_mm[2]), 1], dtype=float).reshape((4, 1))
        inb = self._MainApp._MaskNib[self._TrajectoryNumber]
        zoom = inb.header.get_zooms()
        data = self._MainApp.FinalMaskRaw[self._TrajectoryNumber].astype(int)
        TargetIJK = np.array(np.where(data == 5)).flatten()
        if TargetIJK.size < 3:
            raise ValueError('Intended target (label 5) was not found in the Step 1 mask.')
        inv_affine = np.linalg.inv(inb.affine)
        AffIJK = np.round(np.dot(inv_affine, ras)).flatten()[:3]
        DiffIJK = AffIJK - TargetIJK
        return float(DiffIJK[0] * zoom[0]), float(DiffIJK[1] * zoom[1])

    def _origin_feasible_ras_mm(self,path):
        '''Origin (Loc X/Y/Z) of a Brainsight trajectory export, in NIfTI RAS mm.'''
        R = self._MainApp.ReadTrajectory(bGetID=False,sel_fname=path)
        if getattr(R, 'ndim', 2) == 3:
            R = R[:, :, 0]
        return np.asarray(R[:3, 3], dtype=float)

    def DeviceFrameSteering(self,XSteering, YSteering):
        '''Map GUI electronic steering into simulation-domain axes.

        Changed on remopd/feasible-traj (TW / Brainsight): hydrophone checks showed
        GUI +Y is opposite the device/domain +Y. Sam asked that this swap apply
        only when BabelBrain is launched from Brainsight, so Slicer and Localite
        keep the identity map until a shared convention exists. Mechanical X/Y
        are already domain coordinates and are not mapped here.
        '''
        # if self.FlipSteeringY:
        #     return XSteering, -YSteering
        return XSteering, YSteering

    @Slot()
    def ApplyFeasibleTrajectory(self):
        '''Park the array on a Brainsight feasible pose; steer back to intended.

        remopd/feasible-traj: intended trajectory (already loaded) stays label 5.
        The user picks the feasible Brainsight .txt (no retyped RAS). Mechanical
        X/Y slide the array to that pose; steering is the opposite offset so the
        electronic focus stays on intended. DeviceFrameSteering is an involution,
        so the same map fills the GUI when Brainsight Y is flipped in the solver.
        '''
        start = ''
        mat4 = self._MainApp.Config.get('Mat4Trajectory') or ''
        if mat4 and os.path.isfile(mat4):
            start = os.path.dirname(mat4)
        elif self._MainApp.Config.get('OutputFilesPath'):
            start = self._MainApp.Config['OutputFilesPath']
        if self._MainApp.Config['TrajectoryType']=='localite':
            fileext = 'trajectory (*.xml *.XML)'
        else:
            fileext = 'trajectory (*.txt)'
        path, _ = QFileDialog.getOpenFileName(
            self,
            'Select feasible trajectory',
            start,
            fileext)
        if not path:
            return
        try:
            masks = getattr(self._MainApp, '_outnameMask', None)
            idx = getattr(self, '_TrajectoryNumber', 0)
            if not masks:
                raise ValueError('Run Step 1 first so the simulation mask exists.')
            mask_path = masks[idx]
            ras = self._origin_feasible_ras_mm(path)
            mech_x, mech_y = self.mechanical_xy_from_feasible_ras_mm(ras)
            # Domain steer that keeps the focus on label 5 after the array slides.
            gui_x, gui_y = self.DeviceFrameSteering(-mech_x, -mech_y)
        except Exception as e:
            QMessageBox.critical(self, 'Apply feasible trajectory', str(e))
            return

        self.Widget.XMechanicSpinBox.setValue(np.round(mech_x, 1))
        self.Widget.YMechanicSpinBox.setValue(np.round(mech_y, 1))
        self.Widget.XSteeringSpinBox.setValue(np.round(gui_x, 1))
        self.Widget.YSteeringSpinBox.setValue(np.round(gui_y, 1))

        xmin = self.Widget.XSteeringSpinBox.minimum()
        xmax = self.Widget.XSteeringSpinBox.maximum()
        ymin = self.Widget.YSteeringSpinBox.minimum()
        ymax = self.Widget.YSteeringSpinBox.maximum()
        warn = []
        if not (xmin <= gui_x <= xmax) or not (ymin <= gui_y <= ymax):
            warn.append('Steering is outside the allowed range and was clamped.')
        mxmin = self.Widget.XMechanicSpinBox.minimum()
        mxmax = self.Widget.XMechanicSpinBox.maximum()
        mymin = self.Widget.YMechanicSpinBox.minimum()
        mymax = self.Widget.YMechanicSpinBox.maximum()
        if not (mxmin <= mech_x <= mxmax) or not (mymin <= mech_y <= mymax):
            warn.append('Mechanical X/Y are outside the allowed range and were clamped.')
        extra = ('\n\n' + ' '.join(warn)) if warn else ''
        QMessageBox.information(
            self,
            'Apply feasible trajectory',
            'Mechanical X, Y (mm): %0.1f, %0.1f\n'
            'Steering X, Y (mm): %0.1f, %0.1f\n\n'
            'Mechanical slides the array to the feasible pose. '
            'Steering is the opposite offset so the focus stays on the intended target.'
            '%s' % (mech_x, mech_y, gui_x, gui_y, extra))    
       
    @Slot()
    def ZSteeringUpdate(self,value):
        self._ZSteering =self.Widget.ZSteeringSpinBox.value()/1e3

    @Slot()
    def EnableRefocusing(self,value):
        bRefocus =self.Widget.RefocusingcheckBox.isChecked()
        if bRefocus:
            self.Widget.XSteeringSpinBox.setValue(-self.Widget.XMechanicSpinBox.value())
            self.Widget.YSteeringSpinBox.setValue(-self.Widget.YMechanicSpinBox.value())
            if hasattr(self.Widget,'DistanceConeToFocusSpinBox'):
                self.Widget.ZSteeringSpinBox.setValue(
                    self.CalculateDistanceFromSkin()-self.Widget.DistanceConeToFocusSpinBox.value())
            elif  hasattr(self.Widget,'SkinDistanceSpinBox'):
                self.Widget.ZSteeringSpinBox.setValue(self.CalculateDistanceFromSkin()+self.Widget.SkinDistanceSpinBox.value())
            else: #dome Tx
                self.Widget.ZSteeringSpinBox.setValue(-self.Widget.ZMechanicSpinBox.value())
            
        self.Widget.XSteeringSpinBox.setEnabled(not bRefocus)
        self.Widget.YSteeringSpinBox.setEnabled(not bRefocus)
        self.Widget.ZSteeringSpinBox.setEnabled(not bRefocus)
        
    def NotifyGeneratedMask(self):
        self.Widget._DistanceFromSkin=np.nan
        self._SyncActiveTrajectoryFromMainApp()
        self.CalculateDistanceFromSkin()
        self.ZSteeringUpdate(0)

    @Slot()
    def _ResolveSimulationFilenames(self):
        #we create an object to do a dryrun to recover filenames
        dry=RunAcousticSim(self._MainApp,bDryRun=True)
        FILENAMES = dry.run()

        self._FullSolName=FILENAMES['FilesSkull']
        self._WaterSolName=FILENAMES['FilesWater']

    def _ExistingSimulationFiles(self):
        for sskull,swater in zip(self._FullSolName,self._WaterSolName):
            if not(os.path.isfile(sskull) and os.path.isfile(swater)):
                return False
        return True

    def _PromptReuseOrRecalc(self):
        #we can use the first entry, this is valid for all files in the list
        Skull=ReadFromH5py(self._FullSolName[0])
        XSteering=Skull['XSteering']
        YSteering=Skull['YSteering']
        ZSteering=Skull['ZSteering']
        if 'RotationZ' in Skull:
            RotationZ=Skull['RotationZ']
        else:
            RotationZ=0.0

        ret = QMessageBox.question(self,'', "Acoustic sim files already exist with:.\n"+
                                "XSteering=%3.2f\n" %(XSteering*1e3)+
                                "YSteering=%3.2f\n" %(YSteering*1e3)+
                                "ZSteering=%3.2f\n" %(ZSteering*1e3)+
                                "ZRotation=%3.2f\n" %(RotationZ)+
                                "TxMechanicalAdjustmentX=%3.2f\n" %(Skull['TxMechanicalAdjustmentX']*1e3)+
                                "TxMechanicalAdjustmentY=%3.2f\n" %(Skull['TxMechanicalAdjustmentY']*1e3)+
                                "TxMechanicalAdjustmentZ=%3.2f\n" %(Skull['TxMechanicalAdjustmentZ']*1e3)+
                                "Do you want to recalculate?\nSelect No to reload",
            QMessageBox.Yes | QMessageBox.No)

        if ret == QMessageBox.Yes:
            return True
        self.Widget.XSteeringSpinBox.setValue(XSteering*1e3)
        self.Widget.YSteeringSpinBox.setValue(YSteering*1e3)
        self.Widget.ZSteeringSpinBox.setValue(ZSteering*1e3)
        self.Widget.ZRotationSpinBox.setValue(RotationZ)
        try:
            self.Widget.RefocusingcheckBox.setChecked(Skull['bDoRefocusing'])
        except:
            self.Widget.RefocusingcheckBox.setChecked(Skull['bDoRefocusing'].astype(int))
        if 'DistanceConeToFocus' in Skull and hasattr(self.Widget,'DistanceConeToFocusSpinBox'):
            self.Widget.DistanceConeToFocusSpinBox.setValue(Skull['DistanceConeToFocus']*1e3)
        if 'zLengthBeyonFocalPoint' in Skull:
            self.Widget.MaxDepthSpinBox.setValue(Skull['zLengthBeyonFocalPoint']*1e3)
        self.Widget.XMechanicSpinBox.setValue(Skull['TxMechanicalAdjustmentX']*1e3)
        self.Widget.YMechanicSpinBox.setValue(Skull['TxMechanicalAdjustmentY']*1e3)
        self.Widget.ZMechanicSpinBox.setValue(Skull['TxMechanicalAdjustmentZ']*1e3)
        return False

    def _CreateAcousticWorker(self):
        return RunAcousticSim(self._MainApp)

    def _SimulationFinishedSlot(self):
        return self.EndSimulation


    def GetExport(self):
        Export=super().GetExport()
        Export['Refocusing']=self.Widget.RefocusingcheckBox.isChecked()
        def dict_to_string(d, separator=', ', equals_sign='='):
            return separator.join(f'{key}:{value*1000.0}' for key, value in d.items())
        if self._MultiPoint is not None:
            st =''
            for e in self._MultiPoint:
                st+='[%s] ' % dict_to_string(e)
            Export['MultiPoint']=st
        else:
            self._MultiPoint ='N/A'
         
        for k in ['ZSteering','ZRotation','DistanceConeToFocus','XMechanic','YMechanic','ZMechanic']:
            if hasattr(self.Widget,k+'SpinBox'):
                Export[k]=getattr(self.Widget,k+'SpinBox').value()
        return Export
    
    def GetExtraDataForThermal(self):
        ExtraValues=super().GetExtraDataForThermal()
        ExtraValues['DistanceConeToFocus']=self._LastDistanceConeToFocus
        return ExtraValues         

    @Slot()
    def EndSimulation(self,OutFiles):
        assert(type(OutFiles['FilesSkull']) is list)
        assert(type(OutFiles['FilesWater']) is list)
        
        if self._MultiPoint is None:
            assert(len(OutFiles['FilesSkull'])==1)
            assert(len(OutFiles['FilesWater'])==1)
        else:
            assert(len(OutFiles['FilesSkull'])==len(self._MultiPoint))
            assert(len(OutFiles['FilesSkull'])==len(self._MultiPoint))
            
        self.UpdateAcResults()

    # Phased arrays use a larger figure and select the displayed field from the
    # multifocus column set; the per-trajectory tab/render plumbing is inherited
    # from BabelBaseTx.
    def _AcResultFigure(self):
        return Figure(figsize=(14, 12))

    def _GetActiveFields(self, panel):
        if hasattr(self.Widget, 'SelCombinationDropDown'):
            i = self.Widget.SelCombinationDropDown.currentIndex()
            if i < 0:
                i = 0
        else:
            i = 0
        return panel['IWaterCol'][i], panel['ISkullCol'][i]

    def _LoadAcResultData(self, panel):
        '''Read all steering results for this trajectory and stash the field columns.'''
        AcResults = []
        for fwater, fskull in zip(self._WaterSolName, self._FullSolName):
            Skull = ReadFromH5py(fskull)
            Water = ReadFromH5py(fwater)

            if 'SDR' in Skull and hasattr(self.Widget, 'SDRLabel'):
                self._SDR = Skull['SDR']
                self.Widget.SDRLabel.setText('%0.2f' % (Skull['SDR']))
                panel['SDR'] = Skull['SDR']

            if Skull['bDoRefocusing']:
                SelP = 'p_amp_refocus'
            else:
                SelP = 'p_amp'

            keys = [SelP, 'MaterialMap']
            if 'AirMask' in Skull:
                keys.append('AirMask')
            for t in keys:
                Skull[t] = np.ascontiguousarray(np.flip(Skull[t], axis=2))

            for t in ['p_amp', 'MaterialMap']:
                Water[t] = np.ascontiguousarray(np.flip(Water[t], axis=2))
            Water['p_amp'][:, :, 0] = 0.0

            AcResults.append({'Skull': Skull, 'Water': Water})

        Water = AcResults[0]['Water']
        Skull = AcResults[0]['Skull']

        if Skull['bDoRefocusing']:
            SelP = 'p_amp_refocus'
        else:
            SelP = 'p_amp'

        if self._MainApp.Config['bInUseWithBrainsight']:
            if Skull['bDoRefocusing']:
                #we update the name to be loaded in BSight
                self._MainApp._BrainsightOutput[self._TrajectoryNumber] = self._MainApp._prefix_path[self._TrajectoryNumber] + 'FullElasticSolutionRefocus_Sub_NORM.nii.gz'
            else:
                self._MainApp._BrainsightOutput[self._TrajectoryNumber] = self._MainApp._prefix_path[self._TrajectoryNumber] + 'FullElasticSolution_Sub_NORM.nii.gz'
        self.ExportStep2Results(Skull)

        LocTarget = Skull['TargetLocation']
        print(LocTarget)

        DistanceToTarget = self.Widget.DistanceSkinLabel.property('UserData')
        if 'DistanceConeToFocus' in Skull:
            self._LastDistanceConeToFocus = Skull['DistanceConeToFocus']
        else:
            self._LastDistanceConeToFocus = 0.0

        Water['z_vec'] *= 1e3
        Skull['z_vec'] *= 1e3
        Skull['x_vec'] *= 1e3
        Skull['y_vec'] *= 1e3

        DensityMap = Skull['Material'][:, 0][Skull['MaterialMap']]
        SoSMap = Skull['Material'][:, 1][Skull['MaterialMap']]

        Skull['MaterialMap'][Skull['MaterialMap'] == 3] = 2
        Skull['MaterialMap'][Skull['MaterialMap'] == 4] = 3

        ISkullCol = []
        IWaterCol = []
        sz = AcResults[0]['Water']['p_amp'].shape
        AllSkull = np.zeros((sz[0], sz[1], sz[2], len(AcResults)))
        AllWater = np.zeros((sz[0], sz[1], sz[2], len(AcResults)))
        for n, entry in enumerate(AcResults):
            ISkull = entry['Skull'][SelP] ** 2 / 2 / DensityMap / SoSMap / 1e4
            if not self._MainApp.Config['bForceHomogenousMedium']:
                ISkull[Skull['MaterialMap'] < 3] = 0
            IWater = entry['Water']['p_amp'] ** 2 / 2 / Water['Material'][0, 0] / Water['Material'][0, 1]

            AllSkull[:, :, :, n] = ISkull
            AllWater[:, :, :, n] = IWater
            ISkull /= ISkull.max()
            IWater /= IWater.max()

            ISkullCol.append(ISkull)
            IWaterCol.append(IWater)
        #now we add the max projection of fields, we add it at the top
        AllSkull = AllSkull.max(axis=3)
        AllSkull /= AllSkull.max()
        AllWater = AllWater.max(axis=3)
        AllWater /= AllWater.max()

        ISkullCol.insert(0, AllSkull)
        IWaterCol.insert(0, AllWater)

        Zvec = Skull['z_vec'].copy()
        Zvec -= Zvec[LocTarget[2]]
        Zvec += DistanceToTarget
        XX, ZZX = np.meshgrid(Skull['x_vec'], Zvec)
        YY, ZZY = np.meshgrid(Skull['y_vec'], Zvec)

        # Keep self._AcResults pointing at the active trajectory for any external use.
        self._AcResults = AcResults
        panel.update({
            'AcResults': AcResults, 'Skull': Skull,
            'ISkullCol': ISkullCol, 'IWaterCol': IWaterCol,
            'XX': XX, 'ZZX': ZZX, 'YY': YY, 'ZZY': ZZY,
            'DistanceToTarget': DistanceToTarget, 'LocTarget': LocTarget,
            'xvec': Skull['x_vec'] - Skull['x_vec'][LocTarget[0]],
            'yvec': Skull['y_vec'] - Skull['y_vec'][LocTarget[1]],
            'FullSolName': self._FullSolName, 'WaterSolName': self._WaterSolName,
            'LastDistanceConeToFocus': self._LastDistanceConeToFocus,
        })

    @Slot()
    def UpdateAcResults(self):
        self._MainApp.SetSuccesCode()
        self.Widget.CalculateMechAdj.setEnabled(True)
        if self._bRecalculated:
            self._MainApp.ThermalSim.setEnabled(True)
            # Enable the Step-3 tab for this trajectory now that its acoustic
            # field exists (each thermal tab unlocks with its own Step-2 sim).
            self._MainApp.ThermalSim.EnableTrajectoryTab(self._TrajectoryNumber)
            self._MainApp.hideClockDialog()
            self._MainApp.Widget.tabWidget.setEnabled(True)
        self._showMatplotlibVisualization()
        if self._MultiPoint:
            NiftiSkull=nibabel.load(self._FullSolName[0].split('__Steer')[0]+'_FullElasticSolution_Sub_NORM.nii.gz')
            NiftiWater=nibabel.load(self._FullSolName[0].split('__Steer')[0]+'_Water_FullElasticSolution_Sub_NORM.nii.gz')
        else:
            NiftiSkull=nibabel.load(self._FullSolName[0].split('_DataForSim.h5')[0]+'_FullElasticSolution_Sub_NORM.nii.gz')
            NiftiWater=nibabel.load(self._FullSolName[0].split('_DataForSim.h5')[0]+'_Water_FullElasticSolution_Sub_NORM.nii.gz')

        self._MainApp.UpdateNiftiAcResults(NiftiSkull,NiftiWater,self._TrajectoryNumber)
        
        if hasattr(self.Widget,'CombineTrajectories'):
            for n in range(len(self._MainApp.Config['ID'])):
                self._Widgets[n].CombineTrajectories.setEnabled(self._MainApp.AllAcFieldsDone())
    
    def EnableMultiPoint(self,MultiPoint):
        print('MultiPoint',MultiPoint)
        # Apply the multifocus dropdown to every trajectory tab's form.
        for form in self._Widgets:
            form.MultifocusLabel.setVisible(True)
            form.SelCombinationDropDown.setVisible(True)
            while form.SelCombinationDropDown.count()>0:
                form.SelCombinationDropDown.removeItem(0)
            form.SelCombinationDropDown.addItem('ALL')
            for c in MultiPoint:
                form.SelCombinationDropDown.addItem('X:%2.1f Y:%2.1f Z:%2.1f' %(c['X']*1e3,c['Y']*1e3,c['Z']*1e3))
            form.SelCombinationDropDown.currentIndexChanged.connect(self.UpdateAcResults)
        self._MultiPoint = MultiPoint


class RunAcousticSim(QObject):

    finished = Signal(object)
    endError = Signal()
    logTelemetry = Signal(str)

    def __init__(self,mainApp,bDryRun=False):
        super().__init__()
        self._mainApp=mainApp
        self._bDryRun=bDryRun

    def run(self):
        deviceName=self._mainApp.Config['ComputingDevice']
        COMPUTING_BACKEND=self._mainApp.Config['ComputingBackend']
        basedir,ID=os.path.split(os.path.split(self._mainApp.Config['T1WIso'])[0])
        basedir+=os.sep
        Target=[self._mainApp.Config['ID'][self._mainApp.AcSim._TrajectoryNumber]+'_'+self._mainApp.Config['TxSystem']]

        InputSim=self._mainApp._outnameMask

        bRefocus = self._mainApp.AcSim.Widget.RefocusingcheckBox.isChecked()
        #we can use mechanical adjustments in other directions for final tuning
        TxMechanicalAdjustmentX= self._mainApp.AcSim.Widget.XMechanicSpinBox.value()/1e3 #in m
        TxMechanicalAdjustmentY= self._mainApp.AcSim.Widget.YMechanicSpinBox.value()/1e3  #in m
        TxMechanicalAdjustmentZ= self._mainApp.AcSim.Widget.ZMechanicSpinBox.value()/1e3  #in m
        ###############
        ZSteering=self._mainApp.AcSim.Widget.ZSteeringSpinBox.value()/1e3  #Add here the final adjustment)
        XSteering=self._mainApp.AcSim.Widget.XSteeringSpinBox.value()/1e3
        YSteering=self._mainApp.AcSim.Widget.YSteeringSpinBox.value()/1e3

        if XSteering==0.0 and YSteering==0.0 and ZSteering==0.0:
            XSteering=1e-6
        ##############
        RotationZ=self._mainApp.AcSim.Widget.ZRotationSpinBox.value()

        print('ZSteering',ZSteering*1e3)
        print('RotationZ',RotationZ)

        Frequencies = [self._mainApp._Frequency]
        basePPW=[self._mainApp._BasePPW]
        T0=time.time()

        kargs={}
        kargs['ID']=ID
        kargs['deviceName']=deviceName
        kargs['is_custom_tx'] = self._mainApp.Config['is_custom_tx']
        kargs['geometry_type'] = self._mainApp.Config['TxType']
        kargs['elements'] = self._mainApp.AcSim.Config['Elements']
        kargs['num_elements'] = self._mainApp.AcSim.Config['NumElements']
        kargs['element_size'] = self._mainApp.AcSim.Config['ElementSize']
        kargs['coordinate_system'] = self._mainApp.AcSim.Config.get('CoordinateSystem','cartesian')
        if self._mainApp.Config['TxType'] == 'custom_3D':
            kargs['element_normals'] = self._mainApp.AcSim.Config['ElementNormals']
            kargs['element_properties'] = self._mainApp.AcSim.Config['ElementProperties']
            kargs['element_subsets'] = self._mainApp.AcSim.Config['ElementSubsets']
            kargs['TxSet'] = self._mainApp.AcSim.Widget.SelTxSetDropDown.currentText() if hasattr(self._mainApp.AcSim.Widget,'SelTxSetDropDown') else 'Total'
        kargs['Aperture'] = self._mainApp.AcSim.Config['TxDiam']
        kargs['FocalLength'] = self._mainApp.AcSim.Config['FocalLength']
        kargs['COMPUTING_BACKEND']=COMPUTING_BACKEND
        kargs['basePPW']=basePPW
        kargs['basedir']=basedir
        kargs['TxMechanicalAdjustmentZ']=TxMechanicalAdjustmentZ
        kargs['TxMechanicalAdjustmentX']=TxMechanicalAdjustmentX
        kargs['TxMechanicalAdjustmentY']=TxMechanicalAdjustmentY
        kargs['XSteering']=XSteering
        kargs['YSteering']=YSteering
        kargs['ZSteering']=ZSteering
        kargs['RotationZ']=RotationZ
        kargs['Frequencies']=Frequencies
        kargs['zLengthBeyonFocalPointWhenNarrow']=self._mainApp.AcSim.Widget.MaxDepthSpinBox.value()/1e3
        kargs['bDoRefocusing']=bRefocus
        if hasattr(self._mainApp.AcSim.Widget,'DistanceConeToFocusSpinBox'):
            DistanceConeToFocus=self._mainApp.AcSim.Widget.DistanceConeToFocusSpinBox.value()/1e3
            kargs['DistanceConeToFocus']=DistanceConeToFocus
        kargs['MultiPoint'] =self._mainApp.AcSim._MultiPoint
        kargs['bDryRun'] = self._bDryRun
        kargs|=self._mainApp.CommomAcOptions()
 
        queue=Queue()
        if self._bDryRun == False:
            #in real run, we run this in background
            # Start mask generation as separate process.
            fieldWorkerProcess = Process(target=CalculateFieldProcess, 
                                        args=(queue,Target,self._mainApp.Config['TxSystem']),
                                        kwargs=kargs)
            fieldWorkerProcess.start()      
                
            # progress.
            T0=time.time()
            bNoError=True
            OutFiles=None
            while fieldWorkerProcess.is_alive():
                time.sleep(0.1)
                while queue.empty() == False:
                    cMsg=queue.get()
                    if type(cMsg) is str:
                        print(cMsg,end='')
                        if 'CTS:' in cMsg:
                            self.logTelemetry.emit(cMsg)
                        if '--Babel-Brain-Low-Error' in cMsg:
                            self.logTelemetry.emit("CTS:L1:S2: "+cMsg)
                            bNoError=False
                    else:
                        assert(type(cMsg) is dict)
                        OutFiles=cMsg
            fieldWorkerProcess.join()
            while queue.empty() == False:
                cMsg=queue.get()
                if type(cMsg) is str:
                    print(cMsg,end='')
                    if 'CTS:' in cMsg:
                        self.logTelemetry.emit(cMsg)
                    if '--Babel-Brain-Low-Error' in cMsg:
                        self.logTelemetry.emit("CTS:L1:S2: "+cMsg)
                        bNoError=False
                else:
                    assert(type(cMsg) is dict)
                    OutFiles=cMsg
            if bNoError:
                TEnd=time.time()
                TotalTime = TEnd-T0
                print('Total time',TotalTime)
                print("*"*40)
                print("*"*5+" DONE ultrasound simulation.")
                print("*"*40)
                self.logTelemetry.emit("CTS:L2:S2: TOTAL TIME " + str(TotalTime))
                self._mainApp.UpdateComputationalTime('ultrasound',TotalTime)
                self.finished.emit(OutFiles)
            else:
                print("*"*40)
                print("*"*5+" Error in execution.")
                print("*"*40)
                self.endError.emit()
        else:
            #in dry run, we just recover the filenames
            return CalculateFieldProcess(queue,Target,self._mainApp.Config['TxSystem'],**kargs)

