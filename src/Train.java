import java.awt.Rectangle;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

/** Offline model training and evaluation on registered optical crops. */
public class Train {
    static List<Forest.Sample> read(Path manifest) throws IOException {
        var samples=new ArrayList<Forest.Sample>();
        BufferedImage a=null,b=null;
        String previous="";
        try(var lines=Files.newBufferedReader(manifest)) {
            String line;
            while((line=lines.readLine())!=null) {
                String[] fields=line.split("\t");
                if(fields.length!=7) throw new IOException("Expected seven tab-separated fields");
                String key=fields[0]+"\t"+fields[1];
                if(!key.equals(previous)) {
                    a=ImageIO.read(new File(fields[0]));
                    b=ImageIO.read(new File(fields[1]));
                    if(a==null||b==null||a.getWidth()!=b.getWidth()||a.getHeight()!=b.getHeight())
                        throw new IOException("Invalid pair: "+key);
                    previous=key;
                }
                int[] v=Arrays.stream(fields,2,7).mapToInt(Integer::parseInt).toArray();
                if(v[4]<0||v[4]>3) throw new IOException("Invalid label");
                var box=new Rectangle(v[0],v[1],v[2],v[3]).intersection(new Rectangle(a.getWidth(),a.getHeight()));
                if(box.width<3||box.height<3) continue;
                samples.add(new Forest.Sample(Vision.features(a,b,box,new Vision.Shift(0,0,0)),v[4]));
            }
        }
        if(samples.isEmpty()) throw new IOException("No usable regions");
        return samples;
    }
    static void evaluate(Forest forest,List<Forest.Sample> data) {
        int[][] matrix=new int[4][4];
        for(var row:data) matrix[row.label()][Forest.argmax(forest.votes(row.x()))]++;
        int right=0;
        double macro=0;
        System.out.println("Rows = actual, columns = predicted");
        for(int i=0;i<4;i++) {
            right+=matrix[i][i];
            int denom=0;
            for(int j=0;j<4;j++) denom+=matrix[i][j]+matrix[j][i];
            double f1=denom==0?0:2.0*matrix[i][i]/denom;
            macro+=f1/4;
            System.out.printf("%s  F1 %.4f%n",Arrays.toString(matrix[i]),f1);
        }
        System.out.printf("n=%d accuracy=%.4f macro-F1=%.4f%n",data.size(),(double)right/data.size(),macro);
    }
    public static void main(String[] args) throws IOException {
        if(args.length!=3) throw new IllegalArgumentException("Train train|eval manifest.tsv checkpoint.model");
        var data=read(Path.of(args[1]));
        var path=Path.of(args[2]);
        switch(args[0]) {
            case "train" -> {
                int[] counts=new int[4];
                for(var s:data) counts[s.label()]++;
                System.out.println("Training counts "+Arrays.toString(counts));
                if(Arrays.stream(counts).min().orElseThrow()<2)
                    throw new IllegalArgumentException("Need at least two samples per class");
                Forest.train(data).save(path);
            }
            case "eval" -> evaluate(Forest.load(path),data);
            default -> throw new IllegalArgumentException("Use train or eval");
        }
    }
}
