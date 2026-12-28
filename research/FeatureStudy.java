import java.awt.Rectangle;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

/**
 * Validation-only paired feature ablation. Keep 10 columns so the forest and
 * sampling configuration are identical. Never export a structural model using
 * the application's DV-RGB-1 schema: the feature meanings differ.
 */
public class FeatureStudy {
    // Keep mean RGB change, changed fraction, pre/post brightness and mean
    // horizontal edge change. Replace indices 1,3,4,7,8 with paired structure.
    static double[] structural(BufferedImage a,BufferedImage b,Rectangle r,double[] base) {
        double[] x=base.clone();
        double aa=0,bb=0,ab=0,edgeA=0,edgeB=0,dot=0;
        for(int y=r.y;y<r.y+r.height;y++) for(int j=r.x;j<r.x+r.width;j++) {
            int p=Vision.gray(a.getRGB(j,y)), q=Vision.gray(b.getRGB(j,y));
            double u=p-base[5], v=q-base[6];
            aa+=u*u;
            bb+=v*v;
            ab+=u*v;
            int hx=j==r.x?0:p-Vision.gray(a.getRGB(j-1,y));
            int hy=y==r.y?0:p-Vision.gray(a.getRGB(j,y-1));
            int kx=j==r.x?0:q-Vision.gray(b.getRGB(j-1,y));
            int ky=y==r.y?0:q-Vision.gray(b.getRGB(j,y-1));
            edgeA+=hx*hx+hy*hy;
            edgeB+=kx*kx+ky*ky;
            dot+=hx*kx+hy*ky;
        }
        int n=r.width*r.height;
        x[1]=(2*ab+n)/(aa+bb+n);
        x[3]=(2*dot+n)/(edgeA+edgeB+n);
        x[4]=Math.sqrt(Math.max(0,(aa+bb-2*ab)/n));
        x[7]=Math.log((bb+n)/(aa+n));
        x[8]=Math.log((edgeB+n)/(edgeA+n));
        return x;
    }

    record Data(List<Forest.Sample> base,List<Forest.Sample> structure) {}

    static Data read(Path file,Set<String> earlier) throws IOException {
        var base=new ArrayList<Forest.Sample>();
        var structure=new ArrayList<Forest.Sample>();
        var seen=new HashSet<String>();
        BufferedImage a=null,b=null;
        String previous=null;
        try(var lines=Files.newBufferedReader(file)) {
            String line;
            while((line=lines.readLine())!=null) {
                String[] f=line.split("\t",-1);
                if(f.length!=7) throw new IOException("Malformed annotation");
                String tile=Benchmark.tile(f[0]);
                if(!tile.equals(Benchmark.tile(f[1])) || earlier.contains(tile))
                    throw new IOException("Wrong tile pair or split overlap: "+tile);
                seen.add(tile);
                String pair=f[0]+"\t"+f[1];
                if(!pair.equals(previous)) {
                    a=ImageIO.read(new File(f[0]));
                    b=ImageIO.read(new File(f[1]));
                    if(a==null || b==null || a.getWidth()!=b.getWidth() || a.getHeight()!=b.getHeight())
                        throw new IOException("Invalid pair: "+tile);
                    previous=pair;
                    if(seen.size()%250==0) System.out.println(file.getFileName()+" tiles read: "+seen.size());
                }
                int[] v=Arrays.stream(f,2,7).mapToInt(Integer::parseInt).toArray();
                Rectangle box=new Rectangle(v[0],v[1],v[2],v[3]);
                if(!new Rectangle(a.getWidth(),a.getHeight()).contains(box)
                        || box.width<3 || box.height<3 || v[4]<0 || v[4]>3)
                    throw new IOException("Invalid box or label: "+tile);
                double[] x=Vision.features(a,b,box,new Vision.Shift(0,0,0));
                base.add(new Forest.Sample(x,v[4]));
                structure.add(new Forest.Sample(structural(a,b,box,x),v[4]));
            }
        }
        earlier.addAll(seen);
        System.out.printf("%s: %,d regions%n",file.getFileName(),base.size());
        return new Data(base,structure);
    }

    static int predict(int[] votes,int margin) {
        int best=1;
        for(int k=2;k<4;k++) if(votes[k]>votes[best]) best=k;
        return votes[best]-votes[0]>=margin?best:0;
    }

    public static void main(String[] args) throws Exception {
        if(args.length!=3) throw new IllegalArgumentException("FeatureStudy splitDir m5-run-002 outDir");
        Path src=Path.of(args[0]),prior=Path.of(args[1]),out=Path.of(args[2]).toAbsolutePath();
        if(Files.exists(out)) throw new IOException("Choose a new output folder");
        for(String file:List.of("fit.tsv","val.tsv","tiles.csv","split.json","balanced.model")) {
            String hash=Benchmark.digest((file.endsWith(".model")?prior:src).resolve(file));
            if(!Files.readAllLines(prior.resolve("sha256.txt")).contains(hash+"  "+file))
                throw new IOException("M5.2 digest mismatch for "+file);
        }
        ImageIO.setUseCache(false);
        var seen=new HashSet<String>();
        var fit=read(src.resolve("fit.tsv"),seen);
        var val=read(src.resolve("val.tsv"),seen);
        System.out.println("Reproducing original balanced forest...");
        Forest control=Forest.trainBalanced(fit.base);
        Path tmp=Files.createTempFile("control",".model");
        try {
            control.save(tmp);
            if(Files.mismatch(tmp,prior.resolve("balanced.model"))!=-1)
                throw new IOException("Control did not reproduce M5.2 model");
        } finally { Files.deleteIfExists(tmp); }
        System.out.println("Control reproduced. Training structural forest...");
        Forest candidate=Forest.trainBalanced(fit.structure);
        Files.createDirectories(out.getParent());
        Files.createDirectory(out);
        int[] margins={1,3,15};
        int[][][][] counts=new int[2][3][4][4];
        try(var pred=new PrintWriter(Files.newBufferedWriter(out.resolve("votes.tsv")));
            var metrics=new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv")));
            var classes=new PrintWriter(Files.newBufferedWriter(out.resolve("classes.csv")))) {
            pred.println("val_row_1based\tactual\tbase0\tbase1\tbase2\tbase3\tstruct0\tstruct1\tstruct2\tstruct3");
            for(int i=0;i<val.base.size();i++) {
                int label=val.base.get(i).label();
                int[][] votes={control.votes(val.base.get(i).x()),candidate.votes(val.structure.get(i).x())};
                pred.print((i+1)+"\t"+label);
                for(int m=0;m<2;m++) {
                    for(int v:votes[m]) pred.print("\t"+v);
                    for(int j=0;j<margins.length;j++)
                        counts[m][j][label][predict(votes[m],margins[j])]++;
                }
                pred.println();
            }
            classes.println("model,actual,support,precision,recall,f1,pred_no_damage,pred_minor,pred_major,pred_destroyed");
            String header="model,margin,accuracy,macro_f1,balanced_accuracy,damage_precision,damage_recall,missed_damage,false_alarms,destroyed_missed_as_undamaged";
            metrics.println(header);
            System.out.println(header);
            for(int m=0;m<2;m++) for(int j=0;j<margins.length;j++) {
                int[][] a=counts[m][j];
                String model=m==0?"base":"structural";
                var s=Benchmark.score(model+"_"+margins[j],a,classes);
                int[] c=BalanceStudy.damageCounts(a);
                String row=String.format(Locale.ROOT,"%s,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%d,%d,%d",
                    model,margins[j],s.accuracy(),s.macroF1(),s.balancedAccuracy(),
                    Benchmark.ratio(c[0],c[0]+c[1]),Benchmark.ratio(c[0],c[0]+c[2]),c[2],c[1],a[3][0]);
                metrics.println(row);
                System.out.println(row);
            }
            if(pred.checkError()||metrics.checkError()||classes.checkError()) throw new IOException("Write failed");
        }
        Files.writeString(out.resolve("sha256.txt"),Files.readString(prior.resolve("sha256.txt"))
                +Benchmark.digest(out.resolve("votes.tsv"))+"  votes.tsv\n");
    }
}
