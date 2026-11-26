import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from Data_Process import Vulcain


class Neptune():
    def __init__(self):
        self.dfs=Vulcain().chip_dict


    def model_test(self):
        """
        Création de l'entrainement.
        :return:
        """
        return