import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import nnls
from scipy.spatial.distance import cdist

from lib.xafs import xanes_analysis

folder = 'D:\\PycharmProjects\\RMC-CF\\data\\model\\'
name = '1'
print(name)
log = np.load(folder + f'{name}_log.npy')
ac_log = log[:, 0]
tau_log = log[:, 1]
moved_N_log = log[:, 2]
mvRange_log = log[:, 3]
mvReso_log = log[:, 4]
rfactor_log = log[:, 5]
ratio_log = log[:, 6:]
plt.plot(ratio_log[:, 0], label=r'$\sum_{N}{a}^{n}_{\text{Cu}}$/$N$')
plt.plot(ratio_log[:, 1], label=r'$\sum_{N}{a}^{n}_{\text{Cu2O}}$/$N$')
plt.plot(ratio_log[:, 2], label=r'$\sum_{N}{a}^{n}_{\text{CuO}}$/$N$')
plt.xlabel(r'accepted step', fontsize=12)
plt.ylabel(r'Total contents of component $j$', fontsize=12)
plt.legend(fontsize=12, frameon=False, loc=(0.6, 0.52))
plt.rcParams['savefig.dpi'] = 1000
plt.show()

ratiop = np.array([0.7, 0.3])
ratioa = np.array([[1.8, 0.9, 0.0],
                   [0.0, 0.3, 0.5]])
ratio_dat = np.loadtxt(folder + f'{name}_ratio.dat', dtype=float)
ratio = ratio_dat[:, :int(ratio_dat.shape[1]//2)]
ratio0 = ratio_dat[:, int(ratio_dat.shape[1]//2):]
ratio_mean = ratio.mean(0).round(3)
print('Cu Cu2O, CuO', ratio_mean, ratio_mean-ratiop@ratioa, ((ratio_mean-ratiop@ratioa)/(ratiop@ratioa)*100).round(1))
#ic1, ic2 = np.where((ratio[:, 0]<=0.1)&(ratio[:, 2]>0.2))[0], np.where(ratio[:, 1]>0.8)[0]
ic1, ic2 = np.where(ratio[:, 0] <= 0.5)[0], np.where(ratio[:, 0] > 0.5)[0]
ac1, ac2 = ratio[ic1].mean(0).round(3), ratio[ic2].mean(0).round(3)
print('N_C1, a_C1', ic1.size, ac1, ac1 - ratioa[1], ((ac1 - ratioa[1])/ratioa[1]*100).round(1))
print('N_C2, a_C2', ic2.size, ac2, ac2 - ratioa[0], ((ac2 - ratioa[0])/ratioa[0]*100).round(1))

fitting_data = np.loadtxt(folder + f'{name}_fitting.dat', dtype=float)
energy = fitting_data[:, 0]
exper0 = fitting_data[:, 1]
fit = fitting_data[:, 2]
ref0 = fitting_data[:, 3:].T

edge = np.where((energy > 8950.3) & (energy < 9030.7))[0]
exper = exper0[edge]
exper_bottom = np.sum(exper ** 2)

ref_lcf = np.array([xanes_analysis(energy, ref0[_], 8979, 30, 50, return_fit=False, return_norm=True, flatten=True) for _ in range(ref0.shape[0])])
lcf =  nnls(ref_lcf[:, edge].T, exper)[0]
print('RMC-CF-rf %.2e'% (np.sum((fit[edge] - exper) ** 2) / exper_bottom))
print('lcf', lcf.round(3), lcf.round(3)-ratiop@ratioa, ((lcf.round(3)-ratiop@ratioa)/(ratiop@ratioa)*100).round(1))
print('lcf-rf %.2e'% (np.sum((lcf @ ref_lcf[:, edge] - exper) ** 2) / exper_bottom))
ax = plt.subplot(111)
ax.plot(energy[edge], exper, 'k', label=r'$M_{\text{T}}$')
ax.plot(energy[edge], fit[edge], 'r', label=r'$M_{\text{RMC-CF}}$')
ax.plot(energy[edge], fit[edge], 'r', linestyle='--', label=r'$\delta M_{\text{RMC-CF}}$')
ax.plot(energy[edge], lcf @ ref_lcf[:, edge], 'g', label=r'$M_{\text{LCF}}$')
ax.plot(energy[edge], lcf @ ref_lcf[:, edge], 'g', linestyle='--', label=r'$\delta M_{\text{LCF}}$')
ax2 = ax.twinx()
ax2.plot(energy[edge], fit[edge]-exper, c='r', alpha=0.5, linestyle='--', label=r'$\delta M_{\text{RMC-CF}}$')
ax2.plot(energy[edge], lcf @ ref_lcf[:, edge]-exper, c='g', alpha=0.5, linestyle='--', label=r'$\delta M_{\text{LCF}}$')
ax.set_xlabel('$E$ [eV]', fontsize=15)
ax.set_ylabel('$M$', fontsize=15)
ax2.set_ylabel(r'$\delta M$', fontsize=15)
ax.legend(fontsize=12, frameon=False)
plt.rcParams['savefig.dpi'] = 1000
plt.show()

_ratio = ratio
_ratio_clip = np.where(_ratio <= 1e-2, 0, _ratio)
nonzero = ~((_ratio_clip == 0).all(0))
_ratio_clip = _ratio_clip[:, nonzero][:, :4]
dist = cdist(_ratio, _ratio)
densities = np.sum(dist < 0.01, axis=1)
fig = plt.figure(figsize=(5.2, 4))
ax = fig.add_axes([0.05, 0.15, 0.75, 0.75], projection='3d', computed_zorder=False)
ax.view_init(elev=20, azim=255, roll=0)
x = _ratio_clip[:, 0]
y = _ratio_clip[:, 1]
z = _ratio_clip[:, 2]
sc = ax.scatter(x, y, z, c=densities, s=100, cmap='plasma', alpha=1)
xmin, xmax = x.min() - (x.max() - x.min()) * 0.1, x.max() + (x.max() - x.min()) * 0.1
ymin, ymax = y.min() - (y.max() - y.min()) * 0.1, y.max() + (y.max() - y.min()) * 0.1
zmin, zmax = z.min() - (z.max() - z.min()) * 0.1, z.max() + (z.max() - z.min()) * 0.1
ax.scatter(x, y, zs=zmin, zdir='z', c='k')
ax.scatter(x, z, zs=ymax, zdir='y', c='k')
ax.scatter(y, z, zs=xmax, zdir='x', c='k')
ax.plot([x.min(), x.max()], [y.min(), y.min()], [zmin, zmin], c='k')
ax.plot([x.min(), x.min()], [y.min(), y.max()], [zmin, zmin], c='k')
ax.plot([x.min(), x.max()], [y.max(), y.max()], [zmin, zmin], c='k')
ax.plot([x.max(), x.max()], [y.min(), y.max()], [zmin, zmin], c='k')
ax.plot([x.min(), x.max()], [ymax, ymax], [z.min(), z.min()], c='k')
ax.plot([x.min(), x.min()], [ymax, ymax], [z.min(), z.max()], c='k')
ax.plot([x.min(), x.max()], [ymax, ymax], [z.max(), z.max()], c='k')
ax.plot([x.max(), x.max()], [ymax, ymax], [z.min(), z.max()], c='k')
ax.plot([xmax, xmax], [y.min(), y.max()], [z.min(), z.min()], c='k')
ax.plot([xmax, xmax], [y.min(), y.min()], [z.min(), z.max()], c='k')
ax.plot([xmax, xmax], [y.min(), y.max()], [z.max(), z.max()], c='k')
ax.plot([xmax, xmax], [y.max(), y.max()], [z.min(), z.max()], c='k')
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_zlim(zmin, zmax)
ax.set_xlabel('Cu', fontsize=12)
ax.set_ylabel('Cu$_2$O', fontsize=12)
ax.set_zlabel('CuO', fontsize=12)
cbar = plt.colorbar(sc)
cbar.set_label('Density', fontsize=12, labelpad=10)
cbar.set_label('Density', fontsize=12, labelpad=10)
plt.rcParams['savefig.dpi'] = 1000
plt.show()



