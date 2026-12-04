import itk

__all__ = [
    "add_rtkprojectors_group",
    "SetForwardProjectionFromArgParse",
    "SetBackProjectionFromArgParse",
]


# Mimicks rtkprojectors_section.ggo. Set backprojection to False for applications
# which only forward project, e.g., rtkiterativefdk.
def add_rtkprojectors_group(parser, backprojection=True):
    rtkprojectors_group = parser.add_argument_group("Projectors")
    rtkprojectors_group.add_argument(
        "--fp",
        "-f",
        help="Forward projection method",
        choices=["Joseph", "CudaRayCast", "JosephAttenuated", "Zeng", "CudaZeng"],
        default="Joseph",
    )
    if backprojection:
        rtkprojectors_group.add_argument(
            "--bp",
            "-b",
            help="Back projection method",
            choices=[
                "VoxelBasedBackProjection",
                "Joseph",
                "CudaVoxelBased",
                "CudaRayCast",
                "JosephAttenuated",
                "Zeng",
                "CudaZeng",
            ],
            default="VoxelBasedBackProjection",
        )
    rtkprojectors_group.add_argument(
        "--step",
        help="Step size along ray (for CudaRayCast only, default to the minimum voxel spacing of the input volume if set to 0)",
        type=float,
        default=0.0,
    )
    rtkprojectors_group.add_argument(
        "--attenuationmap",
        help="Attenuation map relative to the volume to perform the attenuation correction (JosephAttenuated, Zeng and CudaZeng)",
    )
    rtkprojectors_group.add_argument(
        "--sigmazero",
        help="PSF value at a distance of 0 meter of the detector (Zeng and CudaZeng only)",
        type=float,
    )
    rtkprojectors_group.add_argument(
        "--alphapsf",
        help="Slope of the PSF against the detector distance (Zeng and CudaZeng only)",
        type=float,
    )
    rtkprojectors_group.add_argument(
        "--sigmazeroy",
        help="PSF value at a distance of 0 meter of the detector along the second axis of the projections, if not the one of sigmazero (Zeng and CudaZeng only)",
        type=float,
    )
    rtkprojectors_group.add_argument(
        "--alphapsfy",
        help="Slope of the PSF against the detector distance along the second axis of the projections, if not the one of alphapsf (Zeng and CudaZeng only)",
        type=float,
    )
    rtkprojectors_group.add_argument(
        "--inferiorclipimage",
        help="Inferior clip of the ray for each pixel of the projections (Joseph only)",
    )
    rtkprojectors_group.add_argument(
        "--superiorclipimage",
        help="Superior clip of the ray for each pixel of the projections (Joseph only)",
    )


# Mimicks SetBackProjectionFromGgo
def SetBackProjectionFromArgParse(args_info, recon):
    if args_info.attenuationmap is not None:
        attenuation_map = itk.imread(args_info.attenuationmap)
    if args_info.inferiorclipimage is not None:
        inferior_clip_image = itk.imread(args_info.inferiorclipimage)
    if args_info.superiorclipimage is not None:
        superior_clip_image = itk.imread(args_info.superiorclipimage)
    ReconType = type(recon)
    if args_info.bp == "VoxelBasedBackProjection":  # bp_arg_VoxelBasedBackProjection
        recon.SetBackProjectionFilter(ReconType.BackProjectionType_BP_VOXELBASED)
    elif args_info.bp == "Joseph":  # bp_arg_Joseph
        recon.SetBackProjectionFilter(ReconType.BackProjectionType_BP_JOSEPH)
    elif args_info.bp == "CudaVoxelBased":  # bp_arg_CudaVoxelBased
        recon.SetBackProjectionFilter(ReconType.BackProjectionType_BP_CUDAVOXELBASED)
    elif args_info.bp == "CudaRayCast":  # bp_arg_CudaRayCast
        recon.SetBackProjectionFilter(ReconType.BackProjectionType_BP_CUDARAYCAST)
        if args_info.step is not None:
            recon.SetStepSize(args_info.step)
    elif args_info.bp == "JosephAttenuated":  # bp_arg_JosephAttenuated
        if args_info.attenuationmap is None:
            raise RuntimeError(
                "Attenuation map is required with JosephAttenuated back projection (use --attenuationmap)"
            )
        recon.SetBackProjectionFilter(ReconType.BackProjectionType_BP_JOSEPHATTENUATED)
        if args_info.inferiorclipimage is not None:
            recon.SetInferiorClipImage(inferior_clip_image)
        if args_info.superiorclipimage is not None:
            recon.SetSuperiorClipImage(superior_clip_image)
        recon.SetAttenuationMap(attenuation_map)
    elif args_info.bp in ("Zeng", "CudaZeng"):
        projector = (
            ReconType.BackProjectionType_BP_ZENG
            if args_info.bp == "Zeng"
            else ReconType.BackProjectionType_BP_CUDAZENG
        )
        recon.SetBackProjectionFilter(projector)
        if args_info.sigmazero is not None:
            recon.SetSigmaZero(args_info.sigmazero)
        if args_info.alphapsf is not None:
            recon.SetAlphaPSF(args_info.alphapsf)
        if args_info.sigmazeroy is not None:
            recon.SetSigmaZeroY(args_info.sigmazeroy)
        if args_info.alphapsfy is not None:
            recon.SetAlphaPSFY(args_info.alphapsfy)
        if args_info.attenuationmap is not None:
            recon.SetAttenuationMap(attenuation_map)


# Mimicks SetForwardProjectionFromGgo
def SetForwardProjectionFromArgParse(args_info, recon):
    if args_info.attenuationmap is not None:
        attenuation_map = itk.imread(args_info.attenuationmap)
    ReconType = type(recon)
    if args_info.fp == "Joseph":  # fp_arg_Joseph
        recon.SetForwardProjectionFilter(ReconType.ForwardProjectionType_FP_JOSEPH)
    elif args_info.fp == "CudaRayCast":  # fp_arg_CudaRayCast
        recon.SetForwardProjectionFilter(ReconType.ForwardProjectionType_FP_CUDARAYCAST)
        if args_info.step is not None:
            recon.SetStepSize(args_info.step)
    elif args_info.fp == "JosephAttenuated":  # fp_arg_JosephAttenuated
        if args_info.attenuationmap is None:
            raise RuntimeError(
                "Attenuation map is required with JosephAttenuated forward projection (use --attenuationmap)"
            )
        recon.SetForwardProjectionFilter(
            ReconType.ForwardProjectionType_FP_JOSEPHATTENUATED
        )
        recon.SetAttenuationMap(attenuation_map)
    elif args_info.fp in ("Zeng", "CudaZeng"):
        projector = (
            ReconType.ForwardProjectionType_FP_ZENG
            if args_info.fp == "Zeng"
            else ReconType.ForwardProjectionType_FP_CUDAZENG
        )
        recon.SetForwardProjectionFilter(projector)
        if args_info.sigmazero is not None:
            recon.SetSigmaZero(args_info.sigmazero)
        if args_info.alphapsf is not None:
            recon.SetAlphaPSF(args_info.alphapsf)
        if args_info.sigmazeroy is not None:
            recon.SetSigmaZeroY(args_info.sigmazeroy)
        if args_info.alphapsfy is not None:
            recon.SetAlphaPSFY(args_info.alphapsfy)
        if args_info.attenuationmap is not None:
            recon.SetAttenuationMap(attenuation_map)
