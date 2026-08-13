import aerosandbox as asb
import neuralfoil as nf

af = asb.Airfoil("naca0012")
print(nf.get_aero_from_airfoil(af,alpha=5,Re=1e6, model_size="xlarge"))