import java.awt.Rectangle;
import java.awt.image.BufferedImage;

public class FeatureChecks {
    public static void main(String[] args) {
        var a=new BufferedImage(10,10,1);
        var b=new BufferedImage(10,10,1);
        var r=new Rectangle(10,10);
        for(int mode=0;mode<3;mode++) {
            for(int y=0;y<10;y++) for(int x=0;x<10;x++) {
                int gray=mode==0?60:10*x+4*y;
                a.setRGB(x,y,gray*65793);
                b.setRGB(x,y,(mode==2?160-gray:gray+15)*65793);
            }
            double[] original=Vision.features(a,b,r,new Vision.Shift(0,0,0));
            double[] f=FeatureStudy.structural(a,b,r,original);
            for(double value:f) if(!Double.isFinite(value)) throw new AssertionError();
            if(mode<2 && (f[1]!=1 || f[3]!=1 || f[4]!=0)) throw new AssertionError("brightness");
            if(mode==2 && (f[1]>=0 || f[3]>=0)) throw new AssertionError("reversal");
            for(int k:new int[]{0,2,5,6,9}) if(f[k]!=original[k]) throw new AssertionError();
        }
        int[] votes={10,13,12,0};
        if(FeatureStudy.predict(votes,3)!=1 || FeatureStudy.predict(votes,4)!=0
           || FeatureStudy.predict(new int[]{12,12,11,0},1)!=0) throw new AssertionError();
        System.out.println("PASS flat patches, brightness shift, contrast reversal, retained features and vote boundaries");
    }
}
