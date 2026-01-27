# -*- coding: utf-8 -*-
"""
Defines classes run settings

I.e. everything which concerns the settings of the program or optimization 
algorithm such as accuracies, MPC horizon etc.
"""
class RunSet:
    def __init__(self,mpc,folder=None,use_olddir=False,rpl_files=False):
        self.mpc = mpc
        self.folder = folder
        self.use_olddir = use_olddir
        self.rpl_files = rpl_files
        
    def to_string(self):
        return 'RunSet(mpc='+str(self.mpc)+',use_olddir='+str(self.use_olddir)+',rpl_files='+str(self.rpl_files)+')'