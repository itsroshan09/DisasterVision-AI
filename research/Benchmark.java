import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.security.MessageDigest;
import java.security.DigestInputStream;
import javax.imageio.ImageIO;

/** Development comparison on xBD annotation boxes. Never opens the test split. */
public class Benchmark {
    static final String[] LABELS={"no-damage","minor-damage","major-damage","destroyed"};
    static final String[] MODELS={"always-no-damage","synthetic","xbd"};
    record Scores(double accuracy, double macroF1, double balancedAccuracy) {}

    static double ratio(int n,int d) { return d==0 ? 0 : (double)n/d; }

    static Scores score(String name,int[][] matrix,PrintWriter detail) {
        int total=0,correct=0;
        double f1=0,recall=0;
        for (int c=0;c<4;c++) {
            int support=0,predicted=0,tp=matrix[c][c];
            for(int j=0;j<4;j++) {
                support+=matrix[c][j];
                predicted+=matrix[j][c];
            }
            if(support==0) throw new IllegalArgumentException("Validation missing "+LABELS[c]);
            double p=ratio(tp,predicted),r=ratio(tp,support),f=ratio(2*tp,support+predicted);
            total+=support;
            correct+=tp;
            recall+=r;
            f1+=f;
            detail.printf(Locale.ROOT,"%s,%s,%d,%.8f,%.8f,%.8f",name,LABELS[c],support,p,r,f);
            for(int n:matrix[c]) detail.print(","+n);
            detail.println();
        }
        return new Scores(ratio(correct,total),f1/4,recall/4);
    }

    static String digest(Path file) throws Exception {
        var hash=MessageDigest.getInstance("SHA-256");
        try(var stream=new DigestInputStream(Files.newInputStream(file),hash)) {
            stream.transferTo(OutputStream.nullOutputStream());
        }
        return HexFormat.of().formatHex(hash.digest());
    }

    static String tile(String path) {
        return Path.of(path).getFileName().toString().replaceFirst("_(pre|post)_disaster[.]png$","");
    }

    static List<Forest.Sample> read(Path file, Set<String> previous) throws IOException {
        var tiles=new HashSet<String>();
        int rows=0;
        try(var in=Files.newBufferedReader(file)) {
            String line;
            while((line=in.readLine())!=null) {
                String[] fields=line.split("\t",-1);
                if(fields.length!=7) throw new IOException("Malformed manifest "+file);
                String id=tile(fields[0]);
                if(!id.equals(tile(fields[1]))) throw new IOException("Mismatched pair "+id);
                if(previous.contains(id)) throw new IOException("Tile in both splits: "+id);
                tiles.add(id);
                rows++;
            }
        }
        previous.addAll(tiles);
        System.out.printf("Extracting features from %s (%d rows)%n",file,rows);
        var samples=Train.read(file);
        if(samples.size()!=rows) throw new IOException("Unexpected skipped rows in "+file);
        int[] counts=new int[4];
        for(var s:samples) counts[s.label()]++;
        System.out.println("Class counts "+Arrays.toString(counts));
        if(Arrays.stream(counts).min().orElseThrow()<2) throw new IOException("Too few examples per class");
        return samples;
    }

    public static void main(String[] args) throws Exception {
        if(args.length!=2) throw new IllegalArgumentException("Benchmark splitDirectory newRunDirectory");
        ImageIO.setUseCache(false);
        Path src=Path.of(args[0]), out=Path.of(args[1]).toAbsolutePath();
        if(Files.exists(out)) throw new IOException("Choose a new output directory: "+out);
        var seen=new HashSet<String>();
        var fit=read(src.resolve("fit.tsv"),seen);
        var val=read(src.resolve("val.tsv"),seen);
        System.out.println("Training synthetic and xBD forests...");
        Forest synthetic=Vision.baseline(), trained=Forest.train(fit);
        Files.createDirectories(out.getParent());
        Files.createDirectory(out);
        trained.save(out.resolve("xbd.model"));
        trained=Forest.load(out.resolve("xbd.model"));
        int[][][] matrices=new int[3][4][4];
        try(var input=Files.newBufferedReader(src.resolve("val.tsv"));
            var predictions=new PrintWriter(Files.newBufferedWriter(out.resolve("predictions.tsv")));
            var detail=new PrintWriter(Files.newBufferedWriter(out.resolve("classes.csv")));
            var summary=new PrintWriter(Files.newBufferedWriter(out.resolve("metrics.csv")))) {
            predictions.println("tile\tx\ty\tw\th\tactual\tsynthetic\txbd\txbd_votes_0\txbd_votes_1\txbd_votes_2\txbd_votes_3");
            for(var row:val) {
                String[] fields=input.readLine().split("\t");
                int[] votes=trained.votes(row.x());
                int[] labels={0,Forest.argmax(synthetic.votes(row.x())),Forest.argmax(votes)};
                for(int i=0;i<3;i++) matrices[i][row.label()][labels[i]]++;
                predictions.print(tile(fields[0]));
                for(int i=2;i<7;i++) predictions.print("\t"+fields[i]);
                predictions.print("\t"+labels[1]+"\t"+labels[2]);
                for(int v:votes) predictions.print("\t"+v);
                predictions.println();
            }
            detail.println("model,actual,support,precision,recall,f1,pred_no_damage,pred_minor,pred_major,pred_destroyed");
            summary.println("model,n,accuracy,macro_f1,balanced_accuracy");
            for(int i=0;i<3;i++) {
                Scores s=score(MODELS[i],matrices[i],detail);
                String line=String.format(Locale.ROOT,"%s,%d,%.8f,%.8f,%.8f",
                    MODELS[i],val.size(),s.accuracy,s.macroF1,s.balancedAccuracy);
                summary.println(line);
                System.out.println(line);
            }
            if(summary.checkError()||detail.checkError()||predictions.checkError())
                throw new IOException("Failed writing benchmark reports");
        }
        StringBuilder hashes=new StringBuilder();
        for(String file:List.of("tiles.csv","fit.tsv","val.tsv","split.json"))
            hashes.append(digest(src.resolve(file))).append("  ").append(file).append("\n");
        hashes.append(digest(out.resolve("xbd.model"))).append("  xbd.model\n");
        Files.writeString(out.resolve("sha256.txt"),hashes);
        System.out.println("Completed: "+out);
    }
}
