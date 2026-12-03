using Serialization
a,b = ARGS
function delta(x,y)
    if x isa Union{Integer,String,Nothing} || y === nothing
        return x == y
    elseif x isa Number
        return abs(x-y)
    elseif size(x) != size(y)
        return Inf
    elseif eltype(x) <: Integer
        return x == y
    elseif eltype(x) <: Number
        return maximum((abs(u-v) for (u,v) in zip(x,y));init=0.0)
    else
        vals=map(delta,x,y)
        return all(v->v isa Bool,vals) ? all(vals) : maximum(vals;init=0.0)
    end
end
@assert readdir(a)==readdir(b)
for f in readdir(a)
    endswith(f,".bin") || continue
    x=deserialize(joinpath(a,f)); y=deserialize(joinpath(b,f))
    if x isa Tuple
        for (name,u,v) in zip(("index","b","weight","overlap"),x,y)
            println(f,".",name," ",delta(u,v))
        end
    else
        println(f," ",delta(x,y))
    end
end
