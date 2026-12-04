# Reverse Monte Carlo-Combination Fitting (RMC-CF)
RMC-CF is a tool for analyzing XAFS spectrum of heterogeneous sample based on Reverse Monte Carlo(RMC).

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Overview
As a supplimentally method of Linear Combination Fitting (LCF), 

RMC-CF can be applied on XAFS spectrum of heterogeneous sample, which are regarded as being distorted and cannot be handled by LCF.

A model $α_j^n$ contains $N$ blocks and individual compositions of components $J$, is refined by RMC-CF.

The spectrum is calculated from model via the following equation:

$$M_{cal}=\text{log} \frac{N I_0}{∑_N I_1^n }=\text{log}N-\text{log}∑_N exp{[-∑_J{α_j^n μ_j t_0}]}, n∈N, j∈J$$

 
## features
RMC-CF supports experimental spectrum data with 9809 format or simple (# energy-mu) format. 

Default reference spectra of Cu/Fe/Co are placed on `ref` folder classificated by elements. 

For more reference spectra of other elements, creating and placing them on the corresponding `element-named` folders in `ref` folder.
Any other reference spectrum files can be modified and added in the main GUI.

Support the analysis of simultated spectrum calcuated from reference spectrum according to customized heterogeneous model structure.

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/Lizsinta/RMC-CF.git
cd RMC-CF
```
### 2. Create and activate virtual environment
Windows
```bash
python -m venv venv
venv\Scripts\activate
```
Linux / macOS
```bash
python3 -m venv venv
source venv/bin/activate
```
### 3. Install dependencies
Install all required packages from requirements.txt:
```bash
pip install -r requirements.txt
```
### Run the program
```bash
python main.py
```

## For Windows Users
You can directly download the compiled program from **Releases**:
1. Go to the [Latest Release](https://github.com/Lizsinta/RMC-CF/releases/latest)
2. Download `RMC-CF.exe` and `RMC-CF data.zip`
3. Extract `RMC-CF data.zip`, place the `data` and `ref` folder in the **same directory** as the executable file
4. Double-click `RMC-CF.exe` to run the program

## License

The source code created by the authors of this paper is licensed under the **MIT License**.
See the [LICENSE](./LICENSE) file for full license text.

This project uses **PySide6**, which is distributed under the **LGPLv2.1 License**.
We have NOT modified the source code of PySide6.
Users may replace PySide6 with another compatible Qt binding.
For details about PySide6's license, please refer to: https://doc.qt.io/qt-6/lgpl.html
