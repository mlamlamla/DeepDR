# Draws flexibility types

import matplotlib.pyplot as plt
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'
import numpy as np

fig, axs = plt.subplots(1, 4, figsize=(10, 2), dpi=300, sharex='all', sharey='all')
ind1 = np.linspace(0, 1, 100)
ones = np.ones(100)

col_base = '0.6'
col_dev = '0.6'
ls_dev = ':'

plt.xlim(0,4)
plt.ylim(0,4)
for ax in axs.flat:
    ax.plot(np.linspace(0, 1, 100),ones,color=col_base)
    ax.plot(ones,np.linspace(1, 2, 100),color=col_base)
    ax.plot(np.linspace(1, 2, 100),ones*2,color=col_base)
    ax.plot(2*ones,np.linspace(2, 3, 100),color=col_base)
    ax.plot(np.linspace(2, 3, 100),ones*3,color=col_base)
    ax.plot(3*ones,np.linspace(3, 1, 100),color=col_base)
    ax.plot(np.linspace(3, 4, 100),ones,color=col_base)
    ax.arrow(4, -0.003, 0.1, 0, width=0.015, color="k", clip_on=False, head_width=0.12, head_length=0.12)
    ax.arrow(0.003, 4, 0, 0.1, width=0.015, color="k", clip_on=False, head_width=0.12, head_length=0.12)

#Elastic
axs[3].plot(ones,np.linspace(1.5, 2.5, 100),color=col_dev,ls=ls_dev)
axs[3].plot(np.linspace(1, 2, 100),ones*2.5,color=col_dev,ls=ls_dev)
axs[3].plot(ones*2,np.linspace(1.5, 2.5, 100),color=col_dev,ls=ls_dev)
axs[3].plot(np.linspace(1, 2, 100),ones*1.5,color=col_dev,ls=ls_dev)
axs[3].set_title('Elastic Load')
axs[3].set(xlabel='Time t')
axs[3].arrow(1.5, 1, 0, 2, head_width=0.2, head_length=0.1, fc='k', ec='k')
axs[3].arrow(1.5, 3, 0, -2, head_width=0.2, head_length=0.1, fc='k', ec='k')
plt.xticks([])
plt.yticks([])

#Storage
axs[0].plot(ones,np.linspace(2, 2.5, 100),color=col_dev,ls=ls_dev)
axs[0].plot(np.linspace(1, 3, 100),ones*2.5,color=col_dev,ls=ls_dev)
axs[0].set_title('Storage')
axs[0].set(xlabel='Time t')
axs[0].set(ylabel='Load L')
axs[0].arrow(1.5, 1.5, 0, 1.25, head_width=0.2, head_length=0.1, fc='k', ec='k')
axs[0].arrow(2.5, 3.25, 0, -1.25, head_width=0.2, head_length=0.1, fc='k', ec='k')

#Interruptible
axs[1].plot(0.5*ones,np.linspace(1, 2, 100),color=col_dev,ls=ls_dev)
axs[1].plot(np.linspace(0.5, 1.5, 100),ones*2,color=col_dev,ls=ls_dev)
axs[1].plot(1.5*ones,np.linspace(1, 2, 100),color=col_dev,ls=ls_dev)
axs[1].plot(np.linspace(1.5, 2, 100),ones,color=col_dev,ls=ls_dev)
axs[1].plot(2*ones,np.linspace(1, 2, 100),color=col_dev,ls=ls_dev)
axs[1].set(xlabel='Time t')
axs[1].set_title('Interruptible Load')
axs[1].arrow(1.75, 1.5, -1, 0, head_width=0.2, head_length=0.1, fc='k', ec='k')

#Shiftable
axs[2].plot(np.linspace(1, 1.5, 100),ones*1,color=col_dev,ls=ls_dev)
axs[2].plot(1.5*ones,np.linspace(1, 2, 100),color=col_dev,ls=ls_dev)
axs[2].plot(np.linspace(1.5, 2.5, 100),ones*2,color=col_dev,ls=ls_dev)
axs[2].plot(2.5*ones,np.linspace(2, 3, 100),color=col_dev,ls=ls_dev)
axs[2].plot(np.linspace(2.5, 3.5, 100),ones*3,color=col_dev,ls=ls_dev)
axs[2].plot(3.5*ones,np.linspace(3, 1, 100),color=col_dev,ls=ls_dev)
axs[2].set_title('Non-Interruptible Load')
axs[2].set(xlabel='Time t')
axs[2].arrow(0.75, 1.5, 1, 0, head_width=0.2, head_length=0.1, fc='k', ec='k')
axs[2].arrow(1.75, 2.5, 1, 0, head_width=0.2, head_length=0.1, fc='k', ec='k')


plt.savefig("Figures/Flexibility_types_sw2.pdf",bbox_inches='tight')
plt.show()