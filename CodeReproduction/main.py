from Paillier import *
from v import *
from Paticipants import *
import  time

SEED = 42
KPA = 16

PAILLIER = 0

def count_start():
    print("============= start ===============")
    return time.perf_counter()

def count_end(start):
    end = time.perf_counter()
    print()
    print("============== end ===============")
    print(f"用时: {end - start:.6f} s")


start = count_start()
TTP()
DO()

# A. Initialization
## step 1

### @TTP
pk,sk = KeyGen(TTP.KAP,TTP.SEED)
skt = KeySplit(pk, sk, 2, TTP.KAP, TTP.SEED)
gp = Setup()

## step2
### @DO
DO.PK, DO.SK = Key_Gen(gp)
print(DO.PK)
print(DO.SK)

### @MQ




count_end(start)


print("="*80)
if PAILLIER:
   
    pk,sk = KeyGen(bits=KPA*8)
    skt = KeySplit(pk, sk[0], 10)   
    x = plaintextgen(bits=KPA, seed=SEED)
    c = Enc(pk, x, seed=SEED)
    c_list = [PDec_SS(pk, split, c) for split in skt]
    xx = DDec_SS(pk, sk, c_list)
    print('明文:', x)
    print('解密:', xx)