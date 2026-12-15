'''
Custom 3D phased array: elements with their own positions and normals, relative to the focal spot (origin).
Reuses the focused phased array pipeline, building the Tx with generate_array_3d_tx.
'''
import numpy as np
from BabelViscoFDTD.tools.RayleighAndBHTE import SpeedofSoundWater

from TranscranialModeling.babel_integration.integration_templates import babel_integration_flat_array_2D, babel_integration_focused_array
from TranscranialModeling.tx_geometries import generate_array_3d_tx


class RUN_SIM(babel_integration_focused_array.RUN_SIM):
    pass


class BabelFTD_Simulations(babel_integration_focused_array.BabelFTD_Simulations):
    def __init__(self, element_normals=None, element_properties=None, element_subsets=None, TxSet='Total', **kargs):
        self._custom_3D_args = dict(element_normals=element_normals, element_properties=element_properties, element_subsets=element_subsets, TxSet=TxSet)
        super().__init__(**kargs)

    def CreateSimConditions(self, **kargs):
        return super().CreateSimConditions(**self._custom_3D_args, **kargs)

    def GenerateSTLTx(self, prefix): # elements only, no cone
        babel_integration_flat_array_2D.BabelFTD_Simulations.GenerateSTLTx(self, prefix)

    def AddSaveDataSim(self, DataForSim):
        super().AddSaveDataSim(DataForSim)
        DataForSim['TxSet'] = self._custom_3D_args['TxSet']


class SimulationConditions(babel_integration_focused_array.SimulationConditions):
    PPW_SURFACE = 12.0

    def __init__(self, element_normals=None, element_properties=None, element_subsets=None, TxSet='Total', **kargs):
        super().__init__(**kargs)
        self._element_normals = element_normals
        self._element_properties = element_properties
        self._element_subsets = element_subsets or {}
        self._TxSet = TxSet

    def GenTx(self, PPWSurface=None):
        # Selected subset of elements as [first, last] index, all elements for 'Total'
        first, last = self._element_subsets.get(self._TxSet, [0, self._num_elements - 1])

        coordinate_keys = ('R', 'Theta', 'Phi') if self._coordinate_system == 'spherical' else ('X', 'Y', 'Z')
        normal_keys = ('Theta', 'Phi') if self._coordinate_system == 'spherical' else ('X', 'Y', 'Z')

        positions = np.column_stack([self._elements[key] for key in coordinate_keys])[first:last + 1]
        normals = np.column_stack([self._element_normals[key] for key in normal_keys])[first:last + 1]

        self._Tx = generate_array_3d_tx(
            self._Frequency,
            positions,
            element_normals=normals,
            num_elements=len(positions),
            element_properties=dict(self._element_properties),
            focal_length=self._FocalLength,
            rotation_z=self._RotationZ,
            coordinate_sys=self._coordinate_system,
            ppw_surface=PPWSurface or self.PPW_SURFACE,
            sos=SpeedofSoundWater(20.0),
        )
        
        return self._Tx


# Ensures the correct class gets instantiated
BabelFTD_Simulations._SimConditionsClass = SimulationConditions
RUN_SIM._BabelFTDSimClass = BabelFTD_Simulations
