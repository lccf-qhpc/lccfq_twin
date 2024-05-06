# QDTwin: Quantum Digital Twin for Superconducting Device Readout


### Project leadership

* Santiago Núñez-Corrales (PI | NCSA/IQUIST, UIUC) - <nunezco2@illinois.edu>
* Wolfgang Pfaff (Co-PI | IQUIST/UIUC) - <wpfaff@illinois.edu>
* Carlos Costa (Co-PI | IBM) - <chcost@us.ibm.com>

### Graduate Students

* Oliver Wolff (Physics, UIUC)
* Samihr Hermes (Physics, UIUC)

### Contributors

* Marcos Frenkel (Pfaff Lab/NCSA, UIUC)

## Introduction

`QDTwin` is an extensible digital twin model for superconducting quantum hardware written in Python. A *digital 
twin* reproduces and integrates signals from real engineered systems to study their behavior, as well as the 
deviations between simulated trajectories and observed ones. Our work aims to integrated directly into existing 
code driving real instruments.

In this project, we focus on the development of a digital twin for superconducting systems in the Pfaff lab, using 
experimental data to develop and calibrate noise sources relevant to fidelity and operational health of 
superconducting quantum devices. We aim to obtain generalizable conclusions for superconducting quantum hardware 
more broadly.

## Dependencies

* [QuTiP](https://qutip.org)
* [SCqubits](https://github.com/scqubits/scqubits)
* [InfluxDB client](https://docs.influxdata.com/influxdb/cloud/api-guide/client-libraries/python/)

## Funding

This project is funded by the IBM-Illinois Discovery Accelerator Institute (IIDAI), cohort 2023-2024.
