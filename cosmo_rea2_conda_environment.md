name: ELEC_573_Proj
channels:
  - conda-forge
  - nodefaults

dependencies:
  # Core Python (3.12 is well-supported by both geospatial libs and modern PyTorch)
  - python=3.12

  # GRIB1/GRIB2 & Xarray Ecosystem
  - xarray
  - cfgrib        # Primary xarray engine for GRIB1 and GRIB2
  - eccodes       # Underlying ECMWF C-library required by cfgrib
  - dask          # Lazy loading and chunked array processing for large reanalysis files
  - netcdf4       # Useful if converting/saving processed GRIB datasets to NetCDF
  - scipy         # Interpolation and scientific computing utilities

  # Data Manipulation
  - pandas
  - numpy

  # Visualization & Geospatial Plotting
  - matplotlib
  - cartopy       # Essential for rotated pole grids (COSMO-REA2 native projection)
  - seaborn
  - cmocean       # Perceptually uniform colormaps for atmospheric/oceanographic data

  # Jupyter Notebook Environment
  - jupyterlab
  - notebook
  - ipykernel
  - ipywidgets

  # Pip dependencies (Official PyTorch Windows binaries are distributed via pip)
  - pip
  - pip:
      # Install recent stable PyTorch (2.x) for Windows.
      # NOTE: The default below installs the CUDA 12.8 GPU build.
      # If you do NOT have an NVIDIA GPU, comment out the CUDA lines and uncomment the CPU lines.
      
      # --- GPU (CUDA 12.8) ---
      - --extra-index-url https://download.pytorch.org/whl/cu128
      - torch
      - torchvision

      # --- CPU ONLY (Uncomment if no NVIDIA GPU) ---
      # --extra-index-url https://download.pytorch.org/whl/cpu
      # torch
      # torchvision