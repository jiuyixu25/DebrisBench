# Third-party notices

The code in this repository was written by the DebrisBench authors and is released under the MIT License (`LICENSE`).
Two sets of scenes derive from the work of others and keep their terms:

**Railway ballast scans.** The stones in `data/scenes/test/B20` derive from the laser scans of B. Suhr, K. Six,
W. A. Skipper and R. Lewis, *3D scans of two types of railway ballast including shape analysis information*, Zenodo, 2020,
[doi:10.5281/zenodo.3689592](https://doi.org/10.5281/zenodo.3689592), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: every stone was cut into at most eight convex parts,
reduced to their support points, and scaled.

**Volumetric Grasping Network (VGN).** The objects in `data/scenes/test/CH10` are the collision hulls of the forty test
objects distributed with [VGN](https://github.com/ethz-asl/vgn), which its authors took from the BigBIRD, KIT, 3DNet and
YCB object sets. VGN is distributed under the following license.

```
BSD 3-Clause License

Copyright (c) 2020, ETHZ ASL
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

Not redistributed here, and to be obtained from their own sources under their own licenses: the code and weights of VGN
and of Contact-GraspNet (NVIDIA, and the PyTorch port of E. Chun), the image datasets CODD, LCDW and the conveyor set (all
CC BY 4.0, fetched by `scripts/download_images.sh`), and the vision-language models, which are downloaded from the
Hugging Face Hub on first use.
