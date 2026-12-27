import java.awt.Rectangle;
import java.awt.image.BufferedImage;
import java.util.*;

final class Vision {
    record Shift(int dx,int dy,double error) {}

    static int gray(int c) {
        return (77*((c>>16)&255)+150*((c>>8)&255)+29*(c&255))>>8;
    }
    static int delta(int a,int b) {
        return (Math.abs(((a>>16)&255)-((b>>16)&255))+
                Math.abs(((a>>8)&255)-((b>>8)&255))+Math.abs((a&255)-(b&255)))/3;
    }

    // Search the same interior window for each translation. Cap outliers from destruction.
    static Shift align(BufferedImage a,BufferedImage b) {
        int w=a.getWidth(), h=a.getHeight(), m=Math.min(32,Math.min(w,h)/10);
        int step=Math.max(1,(int)Math.sqrt(w*h/6000.0));
        int[] pre=a.getRGB(0,0,w,h,null,0,w);
        int[] post=b.getRGB(0,0,w,h,null,0,w);
        // A textureless reference cannot establish a displacement.
        double sumGray=0, sumSquared=0, residual=0;
        int samples=0;
        for(int j=m;j<h-m;j+=step) for(int i=m;i<w-m;i+=step) {
            int k=j*w+i;
            double value=gray(pre[k]);
            sumGray+=value;
            sumSquared+=value*value;
            residual+=Math.min(55,delta(pre[k],post[k]));
            samples++;
        }
        Shift origin=new Shift(0,0,residual/samples);
        if(residual==0 || sumSquared/samples-Math.pow(sumGray/samples,2)<9) return origin;
        Shift best=origin;
        for(int y=-m;y<=m;y++) for(int x=-m;x<=m;x++) {
            long sum=0;
            int count=0;
            for(int j=m;j<h-m;j+=step) for(int i=m;i<w-m;i+=step) {
                sum+=Math.min(55,delta(pre[j*w+i],post[(j+y)*w+i+x]));
                count++;
            }
            double error=(double)sum/count+0.001*(Math.abs(x)+Math.abs(y));
            if(error<best.error) best=new Shift(x,y,error);
        }
        return best.error<origin.error*.97 ? best : origin;
    }

    // Local contrast mask followed by compact connected components.
    static List<Rectangle> roofs(BufferedImage a) {
        int w=a.getWidth(), h=a.getHeight(), stride=w+1;
        long[] integral=new long[stride*(h+1)];
        for(int y=0;y<h;y++) {
            long row=0;
            for(int x=0;x<w;x++) {
                row+=gray(a.getRGB(x,y));
                integral[(y+1)*stride+x+1]=row+integral[y*stride+x+1];
            }
        }
        boolean[] mask=new boolean[w*h];
        int radius=Math.min(48,Math.min(w,h)/4);
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            int l=Math.max(0,x-radius), r=Math.min(w,x+radius+1);
            int t=Math.max(0,y-radius), b=Math.min(h,y+radius+1);
            long mean=(integral[b*stride+r]-integral[t*stride+r]-integral[b*stride+l]+integral[t*stride+l])/((r-l)*(b-t));
            int c=a.getRGB(x,y);
            mask[y*w+x]=gray(c)>mean+29 && ((c>>8)&255)<((c>>16)&255)+12;
        }
        int[] q=new int[w*h];
        var boxes=new ArrayList<Rectangle>();
        for(int p=0;p<mask.length;p++) if(mask[p]) {
            int n=1, l=w,r=0,t=h,b=0;
            mask[p]=false; q[0]=p;
            for(int i=0;i<n;i++) {
                int x=q[i]%w,y=q[i]/w;
                l=Math.min(l,x);r=Math.max(r,x);t=Math.min(t,y);b=Math.max(b,y);
                for(int yy=Math.max(0,y-1);yy<=Math.min(y+1,h-1);yy++)
                    for(int xx=Math.max(0,x-1);xx<=Math.min(x+1,w-1);xx++) {
                        int k=yy*w+xx;
                        if(mask[k]) {mask[k]=false; q[n++]=k;}
                    }
            }
            int width=r-l+1,height=b-t+1;
            if(Math.min(width,height)>=6 && Math.max(width,height)<=160 &&
               Math.max(width,height)<4*Math.min(width,height) && n>=90 && n>=0.48*width*height)
                boxes.add(new Rectangle(l,t,width,height));
        }
        boxes.sort(Comparator.comparingInt((Rectangle b)->b.width*b.height).reversed());
        return boxes.subList(0,Math.min(1000,boxes.size()));
    }

    static double[] features(BufferedImage a,BufferedImage b,Rectangle box,Shift shift) {
        double[] f=new double[10];
        for(int y=box.y;y<box.y+box.height;y++) for(int x=box.x;x<box.x+box.width;x++) {
            int u=x+shift.dx,v=y+shift.dy;
            int p=a.getRGB(x,y),q=b.getRGB(u,v),d=delta(p,q);
            f[0]+=d; f[1]+=d*d; f[2]+=d>25?1:0; f[3]+=d>50?1:0;
            f[4]+=d>85?1:0; f[5]+=gray(p); f[6]+=gray(q);
            if(x>box.x) {
                int e=delta(p,a.getRGB(x-1,y)), g=delta(q,b.getRGB(u-1,v));
                f[7]+=e; f[8]+=g; f[9]+=Math.abs(e-g);
            }
        }
        for(int i=0;i<f.length;i++) f[i]/=box.width*box.height;
        return f;
    }

    static Forest baseline() {
        var rows=new ArrayList<Forest.Sample>();
        Random rng=new Random(2026);
        var a=new BufferedImage(24,24,1);
        var b=new BufferedImage(24,24,1);
        for(int i=0;i<2400;i++) {
            int label=i%4, roof=125+rng.nextInt(116), light=rng.nextInt(31)-15;
            double fraction=switch(label) {
                case 0 -> rng.nextDouble()*.045;
                case 1 -> .06+rng.nextDouble()*.23;
                case 2 -> .30+rng.nextDouble()*.43;
                default -> .76+rng.nextDouble()*.24;
            };
            for(int y=0;y<24;y++) for(int x=0;x<24;x++) {
                int p=roof+rng.nextInt(15)-7;
                int q=rng.nextDouble()<fraction ? 36+rng.nextInt(97) : p+light+rng.nextInt(11)-5;
                a.setRGB(x,y,p*65793); b.setRGB(x,y,Math.clamp(q,0,255)*65793);
            }
            rows.add(new Forest.Sample(features(a,b,new Rectangle(24,24),new Shift(0,0,0)),label));
        }
        return Forest.train(rows);
    }
}
