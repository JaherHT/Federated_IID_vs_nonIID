"""Visible real aggregation demo. Start the dashboard in a separate terminal.

python -m tools.aggregation_demo --policy round_robin
"""
import argparse
from tools.smoke_benchmarks import main as run
from common.aggregation import METHODS


def main():
    parser=argparse.ArgumentParser(description="Demo real con cuatro clientes y agregador elegido")
    parser.add_argument("--architecture",choices=["centralized","delegated"],default="delegated")
    parser.add_argument("--dataset",choices=["fashion_mnist","kmnist","uci_har","mnist"],default="fashion_mnist")
    parser.add_argument("--policy",choices=["round_robin","lottery","adaptive"],default="round_robin")
    parser.add_argument("--method",choices=METHODS,default="fedavg")
    parser.add_argument("--strategy",choices=["fedavg","logits"],default="fedavg")
    parser.add_argument("--partition",choices=["iid","dirichlet"],default="iid")
    parser.add_argument("--alpha",type=float,default=.5)
    parser.add_argument("--rounds",type=int,default=8)
    parser.add_argument("--samples-per-client",type=int,default=256)
    parser.add_argument("--round-delay",type=float,default=2.)
    parser.add_argument("--port",type=int,default=5097)
    parser.add_argument("--disconnect-aggregator", action="store_true", help="Simular la desconexión de c1 al agregar")
    args=parser.parse_args()
    print("CenFL: el servidor agrega en todas las rondas; no se aplica elección de cliente."
          if args.architecture=="centralized" else "Agregación delegada: un cliente elegido calcula; el servidor actúa como relay.",flush=True)
    run(["--datasets",args.dataset,"--architecture",args.architecture,"--policy",args.policy,"--method",args.method,
         "--strategy",args.strategy,"--partition",args.partition,"--alpha",str(args.alpha),"--rounds",str(args.rounds),
         "--samples-per-client",str(args.samples_per_client),"--round-delay",str(args.round_delay),"--port",str(args.port)]
        + (["--disconnect-aggregator"] if args.disconnect_aggregator else []))


if __name__=="__main__":main()
