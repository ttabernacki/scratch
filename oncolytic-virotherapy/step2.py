import pickle, itertools
from fractions import Fraction as F
from flint import arb, acb, ctx
ctx.prec = 300
lo,hi = pickle.load(open('t0.pkl','rb'))
lo,hi = F(int(lo.p),int(lo.q)), F(int(hi.p),int(hi.q))
def A_(fr): return arb(fr.numerator)/arb(fr.denominator)
# t enclosure as a ball containing [lo,hi]
mid=(lo+hi)/2; rad=(hi-lo)/2
t = A_(mid) + arb(0, float(rad)*2+1e-60)
g,dI,c,dE,al,dV = [A_(F(x)) for x in ("1","322581/100000","135796/10","112903/100000","301451/10000","741935/100000")]
beta=c/dE; kappa=1+beta
I=(t-dI)/(t*t+kappa*t+g*beta); V=t*I; E=beta*I; U=1-I-E-V
J=[[1-I-2*U-V-E,-U,-U,-U],[V,-g*E-dI,-g*I,U],[arb(0),c,-dE,arb(0)],[arb(0),al*dI,arb(0),-dV]]
# char poly coefficients via Faddeev-LeVerrier (exact formulas, interval)
def matmul(X,Y): return [[sum((X[i][k]*Y[k][j] for k in range(4)), arb(0)) for j in range(4)] for i in range(4)]
def tr(X): return X[0][0]+X[1][1]+X[2][2]+X[3][3]
M=[[arb(0)]*4 for _ in range(4)]; cs=[arb(1)]; Id=[[arb(1) if i==j else arb(0) for j in range(4)] for i in range(4)]
for k in range(1,5):
    AM=matmul(J,M) if k>1 else J
    if k>1: AM=[[AM[i][j] for j in range(4)] for i in range(4)]
    # M_k = A M_{k-1} + c_{k-1} I ; c_k = -tr(A M_k)/k
    Mk=[[ (matmul(J,M)[i][j] if k>1 else arb(0)) + cs[-1]*Id[i][j] for j in range(4)] for i in range(4)]
    ck=-tr(matmul(J,Mk))/k; cs.append(ck); M=Mk
a3,a2,a1,a0=cs[1],cs[2],cs[3],cs[4]
print("a3..a0:",a3,a2,a1,a0)
print("RH at t0 (should contain 0):",a3*a2*a1-a1*a1-a3*a3*a0)
w=(a1/a3).sqrt(); print("omega =",w)
iw=acb(0,w)
Jc=[[acb(x) for x in row] for row in J]
def det3(m):
    return (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
def minor(m,i,j): return [[m[r][s] for s in range(4) if s!=j] for r in range(4) if r!=i]
def null_vec(m):
    # column of adjugate: adj[j][i] = (-1)^{i+j} det(minor(i,j)); pick row i with largest-magnitude entries
    best=None
    for i in range(4):
        v=[(-1)**(i+j)*det3(minor(m,i,j)) for j in range(4)]
        mag=max(abs(x).upper() for x in v)
        if best is None or mag>best[0]: best=(mag,v)
    return best[1]
Mq=[[Jc[i][j]-(iw if i==j else 0) for j in range(4)] for i in range(4)]
q=null_vec(Mq)  # adj rows give vectors v with Mq v = 0 (v = cofactors of row i)
JT=[[Jc[j][i] for j in range(4)] for i in range(4)]
Mp=[[JT[i][j]+(iw if i==j else 0) for j in range(4)] for i in range(4)]
p=null_vec(Mp)
def dot(a,b): return sum((a[i].conjugate()*b[i] for i in range(4)), acb(0))
def mv(m,v): return [sum((m[i][j]*v[j] for j in range(4)),acb(0)) for i in range(4)]
print("|Aq - iwq| max:",max(abs(x).upper() for x in [mv(Jc,q)[i]-iw*q[i] for i in range(4)]))
s=dot(p,q); p=[x/s.conjugate() for x in p]; print("<p,q> =",dot(p,q))
def B(x,y):
    xU,xI,xE,xV=x; yU,yI,yE,yV=y
    b1=-(xU*yI+xI*yU)-2*xU*yU-(xU*yV+xV*yU)-(xU*yE+xE*yU)
    b2=(xU*yV+xV*yU)-g*(xI*yE+xE*yI)
    return [b1,b2,acb(0),acb(0)]
def solve(m,b):
    m=[row[:]+[b[i]] for i,row in enumerate(m)]
    n=4
    for k in range(n):
        piv=max(range(k,n),key=lambda r: abs(m[r][k]).lower())
        assert abs(m[piv][k]).lower()>0, "pivot may be zero"
        m[k],m[piv]=m[piv],m[k]
        for r in range(k+1,n):
            f=m[r][k]/m[k][k]
            m[r]=[m[r][j]-f*m[k][j] for j in range(n+1)]
    x=[acb(0)]*n
    for k in reversed(range(n)):
        x[k]=(m[k][n]-sum((m[k][j]*x[j] for j in range(k+1,n)),acb(0)))/m[k][k]
    return x
qb=[x.conjugate() for x in q]
h11=solve(Jc,B(q,qb))                      # A^{-1} B(q,qbar)
M2=[[ (2*iw if i==j else 0)-Jc[i][j] for j in range(4)] for i in range(4)]
h20=solve(M2,B(q,q))                       # (2iw - A)^{-1} B(q,q)
val=-2*dot(p,B(q,h11))+dot(p,B(qb,h20))
l1=val.real/(2*w)
print("l1 enclosure:",l1)
print("certified negative (supercritical)?", l1.upper()<0)
