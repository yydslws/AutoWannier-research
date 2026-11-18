# Bootstrap only: with all switches off, executes the byte-exact pinned baseline source.
import JSON
function structured_dispatch!()
 function option(name)
  for (i,a) in enumerate(ARGS)
   a==name && return ARGS[i+1]
   startswith(a,name*"=") && return split(a,"=";limit=2)[2]
  end
  return nothing
 end
 cfg=option("--config");out=option("--scdm_dir")
 out===nothing && (out=option("-s"))
 out===nothing && (out="./")
 (cfg===nothing || out===nothing) && return # let original ArgParse print its help
 helper=joinpath(@__DIR__,"resolve.py")
 r=JSON.parse(read(`python3 $helper $cfg $out`,String))
 for i in eachindex(ARGS)
  if ARGS[i]=="--config";ARGS[i+1]=r["config"];break
  elseif startswith(ARGS[i],"--config=");ARGS[i]="--config="*r["config"];break;end
 end
 if r["entry"]!==nothing
  for (key,value) in r["environment"];ENV[key]=value;end
  Base.include(Main,r["entry"])
  exit()
 end
end
structured_dispatch!()
