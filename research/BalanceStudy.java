import java.io.*;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

/** Compare a saved M5 baseline with class-balanced bootstrap sampling on identical boxes. */
public class BalanceStudy {
    static void verify(Path src, Path prior) throws Exception {
        var digests=new HashMap<String,String>();
        for(String line:Files.readAllLines(prior.resolve("sha256.txt"))) {
            String[] pair=line.split("  ",2);
            digests.put(pair[1],pair[0]);
        }
        for(String name:List.of("tiles.csv","fit.tsv","val.tsv","split.json","xbd.model")) {
            Path file=(name.equals("xbd.model")?prior:src).resolve(name);
            if(!Benchmark.digest(file).equals(digests.get(name)))
                throw new IOException("M5 checksum mismatch for "+name);
        }
    }

    static int[] damageCounts(int[][] matrix) {
        int tp=0,fp=0,fn=0,tn=matrix[0][0];
        for(int i=1;i<4;i++) {
            fp+=matrix[0][i];
            fn+=matrix[i][0];
            for(int j=1;j<4;j++) tp+=matrix[i][j];
        }
        return new int[]{tp,fp,fn,tn};
    }

    public static void main(String[] args) throws Exception {
        if(args.length!=3) throw new IllegalArgumentException("BalanceStudy splitDir priorRun newRun");
        Path src=Path.of(args[0]),prior=Path.of(args[1]),out=Path.of(args[2]).toAbsolutePath();
        if(Files.exists(out)) throw new IOException("Choose a new output directory: "+out);
        verify(src,prior);
        ImageIO.setUseCache(false);
        var seen=new HashSet<String>();
        var fit=Benchmark.read(src.resolve("fit.tsv"),seen);
        var val=Benchmark.read(src.resolve("val.tsv"),seen);
        var natural=Forest.load(prior.resolve("xbd.model"));
        System.out.println("Training balanced forest...");
        var balanced=Forest.trainBalanced(fit);
        Files.createDirectories(out.getParent());
        Files.createDirectory(out);
        Path checkpoint=out.resolve("balanced.model");
        balanced.save(checkpoint);
        Forest[] models={natural,Forest.load(checkpoint)};
        int[][][] matrices=new int[2][4][4];
        try(var lines=Files.newBufferedReader(src.resolve("val.tsv"));
            var pred=new PrintWriter(Files.newBufferedWriter(out.resolve("predictions.tsv")));
            var detail=new PrintWriter(Files.newBufferedWriter(out.resolve("classes.csv")));
            var metrics=new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv")))) {
            pred.println("tile\tx\ty\tw\th\tactual\tnatural\tbalanced\tvotes0\tvotes1\tvotes2\tvotes3");
            for(var sample:val) {
                String[] row=lines.readLine().split("\t");
                pred.print(Benchmark.tile(row[0]));
                for(int i=2;i<7;i++) pred.print("\t"+row[i]);
                for(int i=0;i<2;i++) {
                    int[] votes=models[i].votes(sample.x());
                    int label=Forest.argmax(votes);
                    matrices[i][sample.label()][label]++;
                    pred.print("\t"+label);
                    if(i==1) for(int v:votes) pred.print("\t"+v);
                }
                pred.println();
            }
            detail.println("model,actual,support,precision,recall,f1,pred_no_damage,pred_minor,pred_major,pred_destroyed");
            String header="model,n,accuracy,macro_f1,balanced_accuracy,damage_precision,damage_recall,missed_damage,false_alarms";
            metrics.println(header);
            System.out.println(header);
            for(int i=0;i<2;i++) {
                String name=i==0?"natural":"balanced";
                var s=Benchmark.score(name,matrices[i],detail);
                int[] c=damageCounts(matrices[i]);
                String line=String.format(Locale.ROOT,"%s,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%d,%d",
                    name,val.size(),s.accuracy(),s.macroF1(),s.balancedAccuracy(),
                    Benchmark.ratio(c[0],c[0]+c[1]),Benchmark.ratio(c[0],c[0]+c[2]),c[2],c[1]);
                metrics.println(line);
                System.out.println(line);
            }
            if(pred.checkError()||detail.checkError()||metrics.checkError()) throw new IOException("Write failed");
        }
        Files.writeString(out.resolve("sha256.txt"),Files.readString(prior.resolve("sha256.txt"))
            +Benchmark.digest(checkpoint)+"  balanced.model\n");
        System.out.println("Completed: "+out);
    }
}
