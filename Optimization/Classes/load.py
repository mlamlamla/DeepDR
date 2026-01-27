# -*- coding: utf-8 -*-
"""
Defines load including profile and expectations.
"""

#Add parent directory
import os, sys
sys.path.insert(0,os.path.pardir)

class Load():
    def __init__(self, ID, exp, prob=None):
        self.ID = ID
        self.exp = exp #eg myopic, no expectation etc.
        #"perfectly" myopic
        if exp == 'myopic' and prob == None:
            self.prob = 1
        else:
            self.prob = prob #probability or other number characterizing exp
            
    def to_string(self):
        return 'Load(ID='+str(self.ID)+',exp='+str(self.exp)+',prob='+str(self.prob)+')'