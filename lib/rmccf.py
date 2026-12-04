import os
import numpy as np
from PySide6.QtCore import QThread, Signal
from math import exp as mexp
from time import perf_counter as timer
from time import time

from scipy.optimize import nnls
from random import uniform

from lib.xafs import xanes_analysis, read_9809_xafs, read_dat, add_gaussian_noise, victoreen_svd, polyfit_svd


def metropolis(r_0, r, tau=0.0):
    if r_0 > r:
        return True
    else:
        if tau == 0:
            return False
        met = mexp(-(r - r_0) / tau)
        judge = uniform(0, 1)
        if judge < met:
            return True
        else:
            return False

class Worker(QThread):
    sig_warning = Signal(str)
    sig_statusbar = Signal(str, int)

    sig_change_tau = Signal(float)
    sig_flush = Signal(int)#, int, float)
    sig_autoend = Signal(int)
    def __init__(self, parent=None, file='', element='', ratio_axis=np.array([]), ratio_plane=np.array([]), snr=50):
        super(Worker, self).__init__(parent)
        self.folder = os.path.dirname(file)
        self.folder_save = self.folder + (r'\RMC' if element == '' else '')
        print(self.folder, self.folder_save)
        file = file.replace('\\', '/')
        self.fname = file.split('/')[-1].split('.')[0]
        self.flag = False
        self.step_count = 0
        self.file = ''
        self.suffix = ''
        self.element = element
        self.species = ['Cu', 'Cu2O', 'CuO']
        self.eref = 8979
        self.e0_ref_i = -1
        self.plot_flag = False

        # energy related
        self.energy = np.array([])
        self.edge = np.array([])
        self.epre = np.array([])
        self.pre_i = np.array([])
        self.efit = np.array([])
        self.emin = -1
        self.emax = -1
        self.edge_temp = np.array([])
        self.edge_change_flag = False

        # spectrum related
        self.exper0 = np.array([])
        self.exper = np.array([])
        self.exper_bottom = np.array([])
        self.ref0 = np.array([])
        self.ref = np.array([])
        self.i1_group = np.array([])
        self.fit = np.array([])

        # model related
        if ratio_axis.size > 0 and ratio_plane.size > 0:
            self.ratio_gauss = np.random.randn(ratio_axis.shape[0], 10, ratio_axis.shape[1]) * 0.1
            self.ratio_axis = ratio_axis.clip(1e-6, None)
            self.ratio_plane = ratio_plane.clip(1e-6, None)
        else:
            self.ratio_gauss = np.array([])
            self.ratio_axis = np.array([])
            self.ratio_plane = np.array([])
        self.noise = snr

        # fitting relate
        self.nblock = 100
        self.std = np.arange(3, dtype=int)
        self.step_size = int(self.nblock / 10)
        self.ratio0 = np.zeros((self.nblock, self.std.size))
        self.ratio = np.zeros((self.nblock, self.std.size))
        self.ratio_best = self.ratio.copy()
        self.i1_limit = mexp(-6)
        mvRange, mvReso = 0.01, 0.01
        self.mvRange = int(mvRange / mvReso)
        self.mvReso = int(1 / mvReso)
        self.ratio_log = np.array([])
        self.ac_log = []
        self.para_log = []

        # metropolis related
        self.tau = 1e-16 * 10 ** np.log10(self.nblock)
        self.r_factor = -1
        self.r_factor_best = -1
        self.r_factor_seq = []
        self.tau_seq = []
        self.auto_tau_flag = False
        self.ac_rate = 0.0

        # timer related
        self.timestamp = 0.0
        self.start_stamp = time()
        self.accum_time = 0.0

    def read(self):
        # read target and reference spectrum
        try:
            e, mu = read_dat(self.folder + '/' + self.fname + '.dat')
        except Exception as e:
            self.sig_warning.emit(f'{e}')
            return False

        # target background removal
        self.energy, mu = np.array(e), np.array(mu)
        e_diff = np.diff(self.energy, prepend=self.energy[-1:])
        ref_i = np.argmax(np.diff(mu, prepend=mu[-1]) / e_diff)
        f_table = os.getcwd() + '\\data\\energy table.dat'
        table_e0 = np.loadtxt(f_table, usecols=2, dtype=float)
        table_ele = np.loadtxt(f_table, usecols=1, dtype=str)
        self.element = table_ele[np.argmin(np.abs(table_e0 - self.energy[ref_i]))]
        self.eref = table_e0[np.argmin(np.abs(table_e0 - self.energy[ref_i]))]
        self.e0_ref_i = np.argmin(np.abs(self.energy - self.eref))
        print(self.eref, self.element)

        ref_folder = os.getcwd() + f'\\ref\\{self.element}'
        self.species = [_.split('.')[0] for _ in os.listdir(ref_folder)]
        self.std = np.arange(len(self.species))

        self.edge = np.where((self.energy < (self.eref + 50)) & (self.energy > (self.eref - 30)))[0]
        self.pre_i = np.where(self.energy < (self.eref - 30))[0]
        self.efit = np.where(self.energy < (self.eref + 50))[0]
        self.epre = self.energy[self.pre_i]
        self.emin, self.emax = self.energy[self.edge[0]], self.energy[self.edge[-1]]

        self.exper0 = xanes_analysis(self.energy, mu, self.eref, en=30, ep=50, return_fit=False, flatten=True, return_norm=False)
        self.exper = self.exper0[self.edge]

        # std. background removal
        ref = []
        for i in self.std:
            file = ref_folder + r'/%s.dat' % self.species[i]
            with open(file, 'r') as f:
                if f.readline().find('9809') == -1:
                    e, mu = read_dat(file)
                else:
                    e, mu = read_9809_xafs(file)
            ut  = xanes_analysis(e, mu, self.eref, en=30, ep=50, return_fit=False, flatten=False, return_norm=True)
            ref.append(np.interp(self.energy, e, ut))
        ref = np.array(ref)
        self.read_ref()
        mu_lcf = (nnls(ref[:, self.edge].T, self.exper)[0] @ ref[:, self.edge])
        print('lcf', nnls(ref[:, self.edge].T, self.exper)[0])
        print('rf', np.sum((mu_lcf - self.exper) ** 2) / np.sum(self.exper ** 2))
        return True

    def read_ref(self):
        f_table = os.getcwd() + '\\data\\energy table.dat'
        table_e0 = np.loadtxt(f_table, usecols=2, dtype=float)
        table_ele = np.loadtxt(f_table, usecols=1, dtype=str)
        self.eref = table_e0[np.where(table_ele == self.element)[0][0]]

        ref_folder = os.getcwd() + f'\\ref\\{self.element}'
        self.species = [_.split('.')[0] for _ in os.listdir(ref_folder)]
        self.std = np.arange(len(self.species))

        # std. background removal
        ref = []
        first_file = True
        for i in self.std:
            file = ref_folder + r'/%s.dat' % self.species[i]
            with open(file, 'r') as f:
                if f.readline().find('9809') == -1:
                    e, mu = read_dat(file)
                else:
                    e, mu = read_9809_xafs(file)
            if self.energy.size == 0 and first_file:
                self.energy = e
                self.pre_i = np.where(self.energy < (self.eref - 30))[0]
                self.pre_i = self.pre_i if self.pre_i.size <= 20 else np.linspace(0, self.pre_i[-1], 20, dtype=int)
                self.energy = self.energy[np.append(self.pre_i, np.where(self.energy > (self.eref - 30))[0])]
                self.emin, self.emax = self.energy[self.energy <= (self.eref - 30)][-1], self.energy[self.energy >= (self.eref + 50)][0]
                self.energy_divide()
            ut, amp, pre = xanes_analysis(e, mu, self.eref, en=30, ep=50, return_fit=True, flatten=False, return_norm=True)
            ref.append(np.interp(self.energy, e, ut+pre/amp))
        self.ref0 = np.array(ref)
        self.ref = self.ref0[:, self.efit]

    def build_model(self):
        self.read_ref()
        ref = []
        ref_lcf = []
        ref_folder = os.getcwd() + f'\\ref\\{self.element}'
        for i in self.std:
            file = ref_folder + r'/%s.dat' % self.species[i]
            with open(file, 'r') as f:
                if f.readline().find('9809') == -1:
                    e, mu = read_dat(file)
                else:
                    e, mu = read_9809_xafs(file)
                ut, amp, epre = xanes_analysis(e, mu, self.eref, en=30, ep=50, return_fit=True, flatten=True,
                                             return_norm=True)
            ref_lcf.append(np.interp(self.energy, e, ut))
            ref.append(np.interp(self.energy, e, mu/amp))
        ref = np.array(ref)
        ref_lcf = np.array(ref_lcf)
        i1fit = np.exp(-(self.ratio_axis[:, self.std] @ (ref[self.std])))
        exper0 = self.ratio_plane @ i1fit

        if self.noise > 0:
            self.exper0 = add_gaussian_noise(exper0, self.noise)
        else:
            self.exper0 = exper0
        print('rf', np.sum((exper0[self.edge] - self.exper0[[self.edge]]) ** 2) / np.sum(self.exper0[self.edge] ** 2))
        self.exper0 = xanes_analysis(self.energy, -np.log(self.exper0), self.eref, en=30, ep=50, return_fit=False, flatten=True, return_norm=False)
        self.exper = self.exper0[self.edge]

        lcf =  nnls(ref_lcf[:, self.edge].T, self.exper)[0]
        print('lcf', lcf)
        print('lcf-rf', np.sum((lcf @ ref_lcf[:, self.edge] - self.exper) ** 2) / np.sum(self.exper ** 2))

    def init(self, ratio_reset=True):
        if self.energy.size == 0:
            self.read_ref()
        # manually run 1 time for updating, for parameters regulation before simulation
        # parameters regulation: std. selection (self.std), fitting energy range (self.edge)
        self.ref = self.ref0[self.std][:, self.efit]
        if ratio_reset:
            self.ratio = np.random.rand(self.nblock, self.std.size).clip(1e-6, None) / self.std.size
            self.ratio0 = self.ratio.copy()
            self.ratio_log = self.ratio.mean(0)
            self.para_log.append(np.array([self.tau, self.step_size, self.mvRange, self.mvReso, self.r_factor]))
            self.ac_log.append(0)
        self.exper = self.exper0[self.edge]
        self.exper_bottom = np.sum(self.exper ** 2)

        self.i1_group = np.exp(-(self.ratio @ self.ref))  # calculated ut group
        self.fit = -np.log(self.i1_group.mean(0))# calculate i1 and sum
        plm_pre = polyfit_svd(self.epre, self.fit[self.pre_i], 1)
        self.fit = self.fit[self.edge] - self.energy[self.edge] * plm_pre[1] - plm_pre[0]

        self.r_factor = np.sum((self.fit - self.exper) ** 2) / self.exper_bottom
        self.r_factor_best = self.r_factor
        self.ratio_best = self.ratio.copy()
        self.r_factor_seq = []

        self.plot_flag = True
        self.sig_flush.emit(0)

    def load(self):
        # reload the previous results
        file = self.folder_save + '/' + self.fname + f'_ratio{self.suffix}.dat'
        with open(file, 'r') as f:
            lines = []
            while True:
                temp = f.readline()
                if temp.find('#') == -1:
                    break
                lines.append(temp)

        lines = np.asarray(lines)
        head_dat = np.char.split(lines, ':')
        head = np.array([_[0][2:] for _ in head_dat])
        dat = np.array([_[1].strip() if len(_) > 1 else '' for _ in head_dat])
        print(head)
        print(dat)
        edge = dat[np.char.find(head, 'emi')>=0][0][:-2]
        self.emin = float(edge.split('-')[0])
        self.emax = float(edge.split('-')[1])

        fitting = np.loadtxt(self.folder_save + '/' + self.fname + f'_fitting{self.suffix}.dat', dtype=float).T
        self.energy = fitting[0]

        self.species = dat[np.char.find(head, 'std')>=0][0].split('-')
        self.std = np.arange(len(self.species))

        self.accum_time = float(dat[np.char.find(head, 'time')>=0][0].split('s')[0].strip())
        self.step_size = int(dat[np.char.find(head, 'step')>=0][0])
        self.step_count = int(dat[np.char.find(head, 'count')>=0][0])
        self.tau = float(dat[np.char.find(head, 'tau')>=0][0])
        if (np.char.find(head, 'r2')>=0).any():
            self.r_factor_best = float(dat[np.char.find(head, 'r2') >= 0][0])
        if (np.char.find(head, 'walk')>=0).any():
            walk = dat[np.char.find(head, 'walk') >= 0][0].split()
            self.mvRange = int(float(walk[0])/float(walk[1]))
            self.mvReso = int(1/float(walk[1]))
        self.energy_divide()
        ratio = np.loadtxt(file, dtype=float)
        self.ratio = ratio[:, :self.std.size]
        self.ratio0 = ratio[:, self.std.size:]
        self.nblock = self.ratio.shape[0]

        self.exper0 = fitting[1]
        self.exper = self.exper0[self.edge]
        self.exper_bottom = np.sum(self.exper ** 2)
        self.ref0 = np.zeros((len(self.species), self.energy.size))
        self.ref0[self.std] += fitting[3:3 + self.std.size]
        self.ref = self.ref0[self.std][:,self.efit]

        f_log = self.folder_save + '/' + self.fname + f'_log{self.suffix}.npy'
        if os.path.exists(f_log):
            d_log = np.load(f_log)
            self.ac_log = d_log[:, 0].tolist()
            self.para_log = d_log[:, 1:6].tolist()
            self.ratio_log = d_log[:, 6:]
        else:
            self.ratio_log = self.ratio.mean(0)
            self.para_log = []
            self.ac_log = []

        ref_lcf = np.array(
            [xanes_analysis(self.energy, self.ref0[_], 8979, 30, 50, return_fit=False, return_norm=True, flatten=True) for _ in
             range(self.ref0.shape[0])])
        lcf = nnls(ref_lcf[:, edge].T, self.exper)[0]
        rf_lcf = np.sum((-lcf @ ref_lcf[:, edge] - self.exper) ** 2) / self.exper_bottom
        print('lcf', lcf)
        print('rf lcf', rf_lcf)

    def lnsolve(self, x, y):
        i1fit = np.exp(-(x @ self.ref))
        u, s, vt = np.linalg.svd(i1fit.T, full_matrices=False)
        s_inv = np.diag(1 / s.clip(1e-6, None))
        a_pinv = vt.T @ s_inv @ u.T
        eigen = (a_pinv @ y).T.clip(1e-6, None)
        eigen[eigen > 0] /= eigen.sum()
        return eigen, (eigen @ i1fit)

    def energy_divide(self):
        self.edge = np.where((self.energy > self.emin) & (self.energy < self.emax))[0]
        self.pre_i = np.where(self.energy < self.emin)[0]
        self.efit = np.where(self.energy < self.emax)[0]
        self.epre = self.energy[self.pre_i]

    def save(self):
        i1 = np.exp(-(self.ratio @ self.ref0[self.std]))
        fit = -np.log(i1.mean(0))
        plm_pre = polyfit_svd(self.epre, fit[self.pre_i], 1)
        fit = fit - self.energy * plm_pre[1] - plm_pre[0]
        rf = np.sum((fit[self.edge] - self.exper) ** 2) / self.exper_bottom
        if not os.path.exists(self.folder_save):
            os.makedirs(self.folder_save)
        fname = self.folder_save + f'/{self.fname}'
        used_std = 'std: '
        for i in self.std:
            used_std += '%s-' % self.species[i]
        used_std = used_std[:-1] + '\n'
        edge_info = f'emin-emax: {self.emin:.1f}-{self.emax:.1f}eV\n'
        time_info = f'time consume: {self.accum_time:.2f}s\n'
        nblock_info = f'nblock: {self.nblock}\n'
        count_info = f'count: {self.step_count}\n'
        step_info = f'step size: {self.step_size}\n'
        walk_info = f'walk param (range, step): {self.mvRange / self.mvReso:.3f} {1 / self.mvReso:.3f}\n'
        rf_info = f'r2: {rf:.8e}\n'
        tau_info = f'tau: {self.tau:.1e}\n'
        ratio_info = ''
        for i in self.std:
            ratio_info += '%s ' % self.species[i]
        ratio_info = ratio_info[:-1]
        np.savetxt(fname + r'_ratio.dat', np.concatenate((self.ratio, self.ratio0), axis=1),
                   fmt='%.3f', header=f'{edge_info}{nblock_info}{time_info}{count_info}'
                                      f'{step_info}{walk_info}{rf_info}{tau_info}{used_std}final({ratio_info}) init({ratio_info})')

        wdata = np.vstack((self.energy, self.exper0, fit))
        for i in self.std:
            wdata = np.vstack((wdata, self.ref0[i]))
        np.savetxt(fname + r'_fitting.dat', wdata.T, fmt='%.8f',
                   header=f'#fitting: e-mu-fit-{used_std[:-1]} [R-factor:{rf:.3e}]')

        if len(self.ac_log) > self.ratio_log.shape[0]:
            self.ac_log = self.ac_log[:self.ratio_log.shape[0]]
            self.para_log = self.para_log[:self.ratio_log.shape[0]]
        elif len(self.ac_log) < self.ratio_log.shape[0]:
            self.ratio_log = self.ratio_log[:len(self.ac_log)]
        np.save(fname + r'_log.npy', np.concatenate((np.array([self.ac_log]).T, np.array(self.para_log), self.ratio_log), axis=1))

    def run(self):
        self.sig_statusbar.emit('Running', 0)
        start_t = timer()
        self.start_stamp = time()
        accum_time = 0.0
        acc = 0
        tau_step = 0.1
        ratio_log = []
        while True:
            self.step_count += 1
            if self.step_count == 2e6:
                self.sig_autoend.emit(0)
                break
            # asynchronous update of fitting range
            if self.edge_change_flag:
                self.energy_divide()
                self.ref = self.ref0[self.std][:, self.efit]
                self.i1_group = np.exp(-(self.ratio @ self.ref))
                self.exper = self.exper0[self.edge]
                self.exper_bottom = np.sum(self.exper ** 2)
                self.edge_change_flag = False
                self.fit = -np.log(self.i1_group.mean(0))
                plm_pre = polyfit_svd(self.epre, self.fit[self.pre_i], 1)
                self.fit = self.fit[self.edge] - self.energy[self.edge] * plm_pre[1] - plm_pre[0]
                self.r_factor = np.sum((self.fit - self.exper) ** 2) / self.exper_bottom
                self.r_factor_best = self.r_factor
                self.plot_flag = True
                self.sig_flush.emit(0)
                self.step_count -= 1
                continue

            # tau tuning by acceptant rate
            if self.step_count % 10000 == 0:
                self.ac_rate = acc / 10000 * self.nblock
                if self.auto_tau_flag:
                    if self.ac_rate < 0.5:
                        self.tau *= (1 + tau_step)
                        self.sig_change_tau.emit(self.tau)
                    elif self.ac_rate > 1:
                        self.tau *= (1 - tau_step)
                        self.sig_change_tau.emit(self.tau)
                acc = 0

            # randomly select self.step_size groups, randomly change [self.step_size, self.std_i.size] ratio
            target = np.random.permutation(self.nblock)[:self.step_size]
            ratio_temp = self.ratio.copy()
            moving = np.random.randint(-self.mvRange, self.mvRange + 1, (target.size, self.std.size)) / self.mvReso
            ratio_temp[target] = (ratio_temp[target] + moving).clip(1e-6, None)  # cut from 0 after change

            # recalculate the changed group->new R2
            self.i1_group[target] = np.exp(-(ratio_temp[target] @ self.ref))
            fit = -np.log(self.i1_group.mean(0))
            plm_pre = polyfit_svd(self.epre, fit[self.pre_i], 1)
            fit = fit[self.edge] - self.energy[self.edge] * plm_pre[1] - plm_pre[0]

            r_factor_new = np.sum((fit - self.exper) ** 2) / self.exper_bottom

            # compared new R2 with old R2
            result = metropolis(self.r_factor, r_factor_new, self.tau)
            accum_time = timer() - start_t
            self.timestamp = self.accum_time + accum_time
            if result:
                # if accepted, update ratio, r2, plotting
                acc += 1
                self.r_factor = r_factor_new
                self.ratio = ratio_temp.copy()
                if self.r_factor < self.r_factor_best:
                    # when new R2 is the lowest R2
                    self.ratio_best = self.ratio.copy()
                    self.r_factor_best = self.r_factor
                self.fit = fit.copy()
                ratio_log.append(self.ratio.mean(0))
                self.para_log.append(np.array([self.tau, self.step_size, self.mvRange, self.mvReso, self.r_factor]))
                self.ac_log.append(self.step_count)
                if len(ratio_log) == 1e5:
                    self.ratio_log = np.vstack((self.ratio_log, np.array(ratio_log)))
                    ratio_log = []
                # replot the fitting spectrum
                self.plot_flag = True
            else:
                # if reject, recover the selected group
                self.i1_group[target] = np.exp(-(self.ratio[target] @ self.ref))
            self.sig_flush.emit(0)
            if not self.flag:
                break
        self.accum_time += accum_time
        self.ratio_log = np.vstack((self.ratio_log, np.array(ratio_log)))
        self.para_log.append(np.array([self.tau, self.step_size, self.mvRange, self.mvReso]))
        self.ac_log.append(self.step_count)