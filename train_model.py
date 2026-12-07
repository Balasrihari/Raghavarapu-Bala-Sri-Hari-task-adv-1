import argparse
from pipeline import train
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/real'); p.add_argument('--output',default='outputs/real'); p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--demo',action='store_true'); a=p.parse_args()
    if a.demo:
        from make_demo import generate
        generate('data/demo'); a.data='data/demo'; a.output='outputs/demo'
    elif 'demo' in a.data.lower(): p.error('Use --demo for synthetic data')
    print(train(a.data,a.output,a.epochs,a.batch_size,a.demo))
