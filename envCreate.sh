conda create -n TIBR4D python=3.10
# In our environment, we use CUDA 12.4
# pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
conda install -c conda-forge colmap
pip install --no-build-isolation -r requirements.txt
pip install --no-build-isolation submodules/diff-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn
pip install --no-build-isolation submodules/diff-gaussian-rasterization_idtogs
pip install --no-build-isolation submodules/diff-gaussian-rasterization_contrastive_f
pip install --no-build-isolation submodules/diff-probility-rasterization

pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"
cd Tracking-Anything-with-DEVA
# pip install -r requirements.txt
git clone ssh://git@github.com/IDEA-Research/Grounded-Segment-Anything
cd Grounded-Segment-Anything
pip install -r requirements.txt
cd segment_anything
cd ../
cd ../
pip install -e .
cd ../