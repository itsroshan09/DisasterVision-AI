import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

public class Checks {
    static int passed;
    static void check(boolean ok,String label) {
        if(!ok) throw new AssertionError(label);
        System.out.println("PASS "+label);
        passed++;
    }
    static String encode(BufferedImage image) throws IOException {
        var bytes=new ByteArrayOutputStream();
        ImageIO.write(image,"png",bytes);
        return Base64.getEncoder().encodeToString(bytes.toByteArray());
    }
    static void invalid(String body,String label) throws IOException {
        try {Server.analyze(body); throw new AssertionError(label);}
        catch(IllegalArgumentException expected){check(true,label);}
    }
    public static void main(String[] args) throws Exception {
        var a=new BufferedImage(128,128,1);
        var b=new BufferedImage(128,128,1);
        var shifted=new BufferedImage(128,128,1);
        var rng=new Random(1);
        for(int y=0;y<128;y++) for(int x=0;x<128;x++) {
            int c=x>=45&&x<75&&y>=40&&y<60?0xdadada:(20+rng.nextInt(28))*65793;
            a.setRGB(x,y,c);
            if(x<124&&y>=3) shifted.setRGB(x+4,y-3,c);
        }
        var s=Vision.align(a,shifted);
        check(s.dx()==4&&s.dy()==-3,"translation");
        check(Vision.roofs(a).size()==1,"one isolated roof");
        check(Vision.roofs(b).isEmpty(),"empty scene");
        var flat=Vision.align(b,a);
        check(flat.dx()==0&&flat.dy()==0,"untextured reference stays fixed");
        Server.model=Vision.baseline();
        String pre=encode(a), post=encode(b), same=pre+"\n"+pre+"\n\n\n";
        check(Server.analyze(same).contains("\"level\":0"),"unchanged image");
        check(Server.analyze(pre+"\n"+post+"\n\n\n45,40,30,20").contains("\"level\":3"),"removed roof");
        check(Server.analyze(pre+"\n"+pre+"\n"+pre+"\n"+post+"\n45,40,30,20").contains("\"sar\":0.8549"),"SAR evidence");
        check(Server.analyze(pre+"\n"+encode(shifted)+"\n\n\n124,90,4,8").contains("\"skipped\":1"),"non-overlap");
        invalid("invalid","truncated request");
        invalid(same+"-1,0,10,10","negative coordinate");
        invalid(same+"0,0,129,4","oversized region");
        invalid(pre+"\n"+pre+"\n"+pre+"\n\n","missing radar image");
        invalid(pre+"\n"+encode(new BufferedImage(65,65,1))+"\n\n\n","dimension mismatch");
        invalid("AAAA\nAAAA\n\n\n","non-image");
        Path file=Files.createTempFile("forest",".model");
        try {
            Server.model.save(file);
            Forest loaded=Forest.load(file);
            double[] x={45,2025,.2,.1,.05,200,155,0,10,10};
            check(Arrays.equals(loaded.votes(x),Server.model.votes(x)),"checkpoint round trip");
        } finally {Files.deleteIfExists(file);}
        System.out.println(passed+" checks passed");
    }
}
