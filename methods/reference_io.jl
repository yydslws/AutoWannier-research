# Included in a job module after reference_transport. Stored arrays use AO x Wannier x k.
function reference_inputs(config,nk)
 ref=h5read(config["reference_ao_path"],"W_AO")
 cross=h5read(config["cross_overlap_path"],"cross_overlap")
 size(ref,3)==size(cross,3)==nk || throw(DimensionMismatch("reference/cross mesh"))
 [Matrix(ref[:,:,k]) for k in 1:nk],[Matrix(cross[:,:,k]) for k in 1:nk]
end
